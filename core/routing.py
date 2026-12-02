"""Fuel and catering truck dispatch.

A *job* is one service visit to one flight: a truck drives to the gate, works
for `service_min`, and must finish by `due_end`. Trucks start at their depot
(fuel farm / flight kitchen), carry a limited load, and go back to the depot
to reload when they run low.

Two dispatchers share the same inputs and outputs:
  * solve_ortools  - plans the whole day with Google OR-Tools (capacitated
                     vehicle routing with time windows and depot reloads)
  * GreedyDispatcher - assigns jobs one at a time, first come first served,
                     the way a dispatcher works on the radio. Used as the
                     baseline and inside the what-if simulator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .timeutil import parse_hhmm

JOB_COLUMNS = ["job_id", "service", "turn_id", "flight", "aircraft_type", "gate",
               "concourse", "demand", "service_min", "earliest", "due_end"]
STOP_COLUMNS = ["service", "truck", "seq", "kind", "job_id", "turn_id", "flight", "location",
                "depart", "arrive", "start", "end", "drive_min", "wait_min", "load_after", "late_min"]


@dataclass
class Fleet:
    service: str
    vehicle_name: str
    depot: str
    size: int
    capacity: float
    capacity_unit: str
    reload_min: int
    shift_start: int
    shift_end: int

    def truck_names(self) -> list[str]:
        prefix = "FT" if self.service == "fueling" else "CT"
        return [f"{prefix}-{i + 1:02d}" for i in range(self.size)]


def fleet_from_config(cfg: Config, service: str, size: int | None = None) -> Fleet:
    s = cfg.services[service]
    return Fleet(
        service=service,
        vehicle_name=s["vehicle_name"],
        depot=s["depot"],
        size=int(size if size is not None else s["fleet_size"]),
        capacity=float(s["capacity"]),
        capacity_unit=s.get("capacity_unit", ""),
        reload_min=int(s["reload_min"]),
        shift_start=parse_hhmm(s["shift"][0]),
        shift_end=parse_hhmm(s["shift"][1]),
    )


def make_job(turn, cfg: Config, service: str, on_gate: float) -> dict | None:
    """The service job for one turn, or None if the turn doesn't need a truck
    (e.g. widebodies on hydrant fuel). `on_gate` is the block-in time."""
    s = cfg.services[service]
    a = cfg.aircraft.loc[turn["aircraft_type"]]
    if service == "fueling":
        if a["fuel_source"] != "truck":
            return None
        demand, dur = float(a["fuel_uplift_gal"]), int(a["fuel_min"])
    else:
        demand, dur = float(a["catering_units"]), int(a["catering_min"])
    return {
        "job_id": f"{'F' if service == 'fueling' else 'C'}-{turn['turn_id']}",
        "service": service, "turn_id": turn["turn_id"], "flight": turn["dep_flight"],
        "aircraft_type": turn["aircraft_type"], "gate": turn["gate"], "concourse": turn["concourse"],
        "demand": demand, "service_min": dur,
        "earliest": float(on_gate) + int(s["start_after_block_in_min"]),
        "due_end": float(turn["std"]) - int(s["finish_before_std_min"]),
    }


def build_jobs(turns: pd.DataFrame, cfg: Config, service: str) -> pd.DataFrame:
    """One job per scheduled turn that needs this service (planned at STA)."""
    rows = [j for _, t in turns.iterrows() if (j := make_job(t, cfg, service, t["sta"])) is not None]
    return pd.DataFrame(rows, columns=JOB_COLUMNS)


@dataclass
class DispatchResult:
    service: str
    method: str
    stops: pd.DataFrame          # every truck movement, incl. reloads
    jobs: pd.DataFrame           # jobs + truck, start, end, late_min, served
    trucks: pd.DataFrame         # per-truck totals
    summary: dict
    status: str = "ok"


# --------------------------------------------------------------------------
# Shared timeline helpers
# --------------------------------------------------------------------------
def avoid_closures(start: float, duration: float, closures) -> float:
    """Earliest time >= start such that [t, t+duration] misses every closure."""
    t = start
    moved = True
    while moved:
        moved = False
        for a, b in closures:
            if t < b and t + duration > a:
                t = b
                moved = True
    return t


@dataclass
class TruckState:
    name: str
    loc: str
    free_at: float
    load: float              # remaining load on board
    stops: list = field(default_factory=list)


class Timeline:
    """Replays a truck's stop sequence with real (float) drive times. Both
    dispatchers build their output through this so the numbers line up."""

    def __init__(self, cfg: Config, fleet: Fleet, closures=()):
        self.cfg, self.fleet, self.closures = cfg, fleet, list(closures)
        self.af = cfg.airfield

    def _move(self, tr: TruckState, dest: str, ready_at: float) -> tuple[float, float, float]:
        drive = self.af.drive_min(tr.loc, dest)
        depart = avoid_closures(max(tr.free_at, ready_at), drive, self.closures)
        return depart, depart + drive, drive

    def plan_reload(self, tr: TruckState) -> dict:
        f = self.fleet
        depart, arrive, drive = self._move(tr, f.depot, tr.free_at)
        start = avoid_closures(arrive, f.reload_min, self.closures)
        return {"kind": "reload", "location": f.depot, "depart": depart, "arrive": arrive,
                "start": start, "end": start + f.reload_min, "drive_min": drive,
                "wait_min": start - arrive, "load_after": f.capacity}

    def plan_job(self, tr: TruckState, job) -> dict:
        drive = self.af.drive_min(tr.loc, job["gate"])
        # Leave as late as possible without missing the earliest start: trucks
        # wait at their current spot, not at the gate.
        ready_at = max(tr.free_at, job["earliest"] - drive)
        depart, arrive, drive = self._move(tr, job["gate"], ready_at)
        start = avoid_closures(max(arrive, job["earliest"]), job["service_min"], self.closures)
        end = start + job["service_min"]
        return {"kind": "job", "location": job["gate"], "depart": depart, "arrive": arrive,
                "start": start, "end": end, "drive_min": drive, "wait_min": start - arrive,
                "load_after": tr.load - job["demand"], "late_min": max(0.0, end - job["due_end"]),
                "job_id": job["job_id"], "turn_id": job["turn_id"], "flight": job["flight"]}

    def apply(self, tr: TruckState, stop: dict) -> None:
        tr.stops.append(stop)
        tr.loc, tr.free_at, tr.load = stop["location"], stop["end"], stop["load_after"]

    def go_home(self, tr: TruckState) -> None:
        if tr.loc != self.fleet.depot and tr.stops:
            depart, arrive, drive = self._move(tr, self.fleet.depot, tr.free_at)
            self.apply(tr, {"kind": "return", "location": self.fleet.depot, "depart": depart,
                            "arrive": arrive, "start": arrive, "end": arrive, "drive_min": drive,
                            "wait_min": 0.0, "load_after": tr.load})


def _collect(service: str, method: str, fleet: Fleet, trucks: list[TruckState],
             jobs: pd.DataFrame, status: str = "ok") -> DispatchResult:
    rows = []
    for tr in trucks:
        for seq, s in enumerate(tr.stops, start=1):
            rows.append({"service": service, "truck": tr.name, "seq": seq, "kind": s["kind"],
                         "job_id": s.get("job_id"), "turn_id": s.get("turn_id"),
                         "flight": s.get("flight"), "location": s["location"],
                         "depart": s["depart"], "arrive": s["arrive"], "start": s["start"],
                         "end": s["end"], "drive_min": s["drive_min"], "wait_min": s["wait_min"],
                         "load_after": s["load_after"], "late_min": s.get("late_min", 0.0)})
    stops = pd.DataFrame(rows, columns=STOP_COLUMNS)
    served = stops[stops["kind"] == "job"].set_index("job_id")
    out = jobs.copy()
    out["truck"] = out["job_id"].map(served["truck"])
    out["start"] = out["job_id"].map(served["start"])
    out["end"] = out["job_id"].map(served["end"])
    out["late_min"] = out["job_id"].map(served["late_min"])
    out["served"] = out["truck"].notna()

    shift = fleet.shift_end - fleet.shift_start
    trows = []
    for tr in trucks:
        st = stops[stops["truck"] == tr.name]
        drive = float(st["drive_min"].sum())
        work = float((st.loc[st["kind"] == "job", "end"] - st.loc[st["kind"] == "job", "start"]).sum())
        reload = float((st.loc[st["kind"] == "reload", "end"] - st.loc[st["kind"] == "reload", "start"]).sum())
        trows.append({"service": service, "truck": tr.name, "jobs": int((st["kind"] == "job").sum()),
                      "reloads": int((st["kind"] == "reload").sum()), "drive_min": drive,
                      "service_min": work, "reload_min": reload,
                      "busy_min": drive + work + reload, "shift_min": shift,
                      "utilization": (drive + work + reload) / shift if shift else 0.0})
    tdf = pd.DataFrame(trows)
    n = len(out)
    late_mask = out["served"] & (out["late_min"] > 0.5)
    summary = {
        "service": service, "method": method, "trucks": fleet.size, "jobs": n,
        "served": int(out["served"].sum()), "unserved": int((~out["served"]).sum()),
        "on_time": int((out["served"] & ~late_mask).sum()), "late": int(late_mask.sum()),
        "on_time_pct": 100.0 * (out["served"] & ~late_mask).sum() / n if n else 100.0,
        "total_late_min": float(out.loc[out["served"], "late_min"].sum()),
        "drive_min": float(tdf["drive_min"].sum()) if len(tdf) else 0.0,
        "reloads": int(tdf["reloads"].sum()) if len(tdf) else 0,
        "utilization": float(tdf["utilization"].mean()) if len(tdf) else 0.0,
    }
    return DispatchResult(service, method, stops, out, tdf, summary, status)


# --------------------------------------------------------------------------
# Greedy (first come, first served)
# --------------------------------------------------------------------------
class GreedyDispatcher:
    """Give each job to the truck that can finish it on time with the least
    driving; if none can, the one that finishes it soonest."""

    def __init__(self, cfg: Config, fleet: Fleet, closures=()):
        self.fleet = fleet
        self.tl = Timeline(cfg, fleet, closures)
        self.trucks = [TruckState(n, fleet.depot, fleet.shift_start, fleet.capacity)
                       for n in fleet.truck_names()]

    def assign(self, job) -> dict | None:
        if not self.trucks:
            return None
        best = None
        for tr in self.trucks:
            trial = TruckState(tr.name, tr.loc, tr.free_at, tr.load)
            plan = []
            if trial.load < job["demand"]:
                r = self.tl.plan_reload(trial)
                self.tl.apply(trial, r)
                plan.append(r)
            j = self.tl.plan_job(trial, job)
            plan.append(j)
            drive = sum(p["drive_min"] for p in plan)
            key = (j["late_min"] > 0.5, j["late_min"], drive, j["end"])
            if best is None or key < best[0]:
                best = (key, tr, plan)
        _, tr, plan = best
        for p in plan:
            self.tl.apply(tr, p)
        return plan[-1] | {"truck": tr.name}

    def finish(self, jobs: pd.DataFrame, method: str = "greedy") -> DispatchResult:
        for tr in self.trucks:
            self.tl.go_home(tr)
        return _collect(self.fleet.service, method, self.fleet, self.trucks, jobs)


def greedy_dispatch(jobs: pd.DataFrame, cfg: Config, fleet: Fleet, closures=()) -> DispatchResult:
    d = GreedyDispatcher(cfg, fleet, closures)
    for _, job in jobs.sort_values(["earliest", "due_end"]).iterrows():
        d.assign(job)
    return d.finish(jobs)


# --------------------------------------------------------------------------
# OR-Tools
# --------------------------------------------------------------------------
def solve_ortools(jobs: pd.DataFrame, cfg: Config, fleet: Fleet,
                  time_limit_s: float | None = None, block_min: int | None = None) -> DispatchResult:
    """Plan the day with OR-Tools using a rolling horizon.

    The day is cut into blocks (by job release time, default 120 min). Each
    block is a capacitated vehicle routing problem with time windows and
    optional reload visits to the depot. Trucks enter each block where the
    previous one left them: position, time free and fuel/load remaining.

    Objective per block: drive time + late_penalty x minutes past due
    + a large penalty for any job left out. Earliest start is hard (the aircraft
    has to be on the gate); due time is soft. Each block's search starts from
    the greedy dispatcher's plan, so a block is never worse than greedy for the
    same starting state. Trucks can finish a block in different places than
    greedy would, so over the whole day OR-Tools usually, but not always, beats
    greedy. Any job a block can't fit is handed to the greedy dispatcher so
    nothing is silently dropped."""
    opt = cfg.services["optimizer"]
    time_limit_s = float(time_limit_s if time_limit_s is not None else opt["time_limit_s"])
    block_min = int(block_min or opt.get("block_min", 120))
    trucks = [TruckState(n, fleet.depot, fleet.shift_start, fleet.capacity) for n in fleet.truck_names()]
    if jobs.empty or fleet.size == 0:
        return _collect(fleet.service, "ortools", fleet, trucks, jobs,
                        "no jobs" if jobs.empty else "no trucks")

    jobs = jobs.sort_values(["earliest", "due_end"]).reset_index(drop=True)
    tl = Timeline(cfg, fleet)
    t0 = int(jobs["earliest"].min())
    block_ids = ((jobs["earliest"] - t0) // block_min).astype(int)
    blocks = [jobs[block_ids == b] for b in sorted(block_ids.unique())]
    per_block = max(0.3, time_limit_s / len(blocks))
    fallback = GreedyDispatcher(cfg, fleet)
    fallback.trucks = trucks  # share state so leftovers queue after planned work
    leftovers = 0
    for block in blocks:
        block = block.reset_index(drop=True)
        routes = _solve_block(block, trucks, cfg, fleet, per_block)
        if routes is None:  # no solution at all: dispatch this block greedily
            for _, job in block.iterrows():
                fallback.assign(job)
            leftovers += len(block)
            continue
        planned = set()
        for tr, seq in zip(trucks, routes, strict=True):
            for item in seq:
                if item is None:
                    if tr.load < fleet.capacity:
                        tl.apply(tr, tl.plan_reload(tr))
                else:
                    job = block.iloc[item]
                    if tr.load < job["demand"]:  # rounding guard
                        tl.apply(tr, tl.plan_reload(tr))
                    tl.apply(tr, tl.plan_job(tr, job))
                    planned.add(job["job_id"])
        for _, job in block[~block["job_id"].isin(planned)].iterrows():
            fallback.assign(job)
            leftovers += 1
    for tr in trucks:
        tl.go_home(tr)
    res = _collect(fleet.service, "ortools", fleet, trucks, jobs)
    res.summary["greedy_fallback_jobs"] = leftovers
    return res


def _solve_block(block: pd.DataFrame, trucks: list[TruckState], cfg: Config, fleet: Fleet,
                 time_limit_s: float) -> list[list[int | None]] | None:
    """Route one block. Returns, per truck, the visit order as block row
    numbers, with None for a reload stop. None if no solution was found."""
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    from ortools.util import optional_boolean_pb2

    opt = cfg.services["optimizer"]
    # Model load in 1%-of-capacity units (rounded up, so the model is never
    # looser than reality); big gallon numbers make the solver crawl.
    unit = max(1.0, fleet.capacity / 100.0)
    cap = int(math.floor(fleet.capacity / unit + 1e-9))
    n_veh = len(trucks)
    job_load = np.ceil(block["demand"].to_numpy() / unit - 1e-9).astype(int)
    # Warm start: what the greedy dispatcher would do with this block.
    sim = GreedyDispatcher(cfg, fleet)
    sim.trucks = [TruckState(tr.name, tr.loc, tr.free_at, tr.load) for tr in trucks]
    row_of = {jid: k for k, jid in enumerate(block["job_id"])}
    for _, job in block.sort_values(["earliest", "due_end"]).iterrows():
        sim.assign(job)
    greedy_seq = [[row_of[st["job_id"]] if st["kind"] == "job" else None for st in tr.stops]
                  for tr in sim.trucks]
    greedy_reloads = sum(x is None for seq in greedy_seq for x in seq)
    n_reload = max(int(math.ceil(job_load.sum() / cap)) + n_veh, greedy_reloads + 1)

    # Nodes: [0..V-1] truck starts, V: shared free end, then reloads, then jobs.
    locations = sorted(set(tr.loc for tr in trucks) | {fleet.depot} | set(block["gate"]))
    loc_idx = {loc: i for i, loc in enumerate(locations)}
    END = n_veh
    R0 = n_veh + 1
    J0 = R0 + n_reload
    node_loc = ([loc_idx[tr.loc] for tr in trucks] + [0] +
                [loc_idx[fleet.depot]] * n_reload + [loc_idx[g] for g in block["gate"]])
    service = [0] * (n_veh + 1) + [fleet.reload_min] * n_reload + block["service_min"].astype(int).tolist()
    demand = [0] * (n_veh + 1) + [-cap] * n_reload + job_load.tolist()
    n_nodes = len(node_loc)

    drive = cfg.airfield.matrix_min(locations)
    drive_int = np.ceil(drive).astype(int)  # round up so the replayed plan is never later than the model
    nl = np.array(node_loc)
    drive_nodes = drive_int[np.ix_(nl, nl)]
    drive_nodes[:, END] = 0  # trucks may finish a block anywhere
    time_nodes = drive_nodes + np.array(service)[:, None]

    manager = pywrapcp.RoutingIndexManager(n_nodes, n_veh, list(range(n_veh)), [END] * n_veh)
    routing = pywrapcp.RoutingModel(manager)
    drive_cb = routing.RegisterTransitMatrix(drive_nodes.tolist())
    time_cb = routing.RegisterTransitMatrix(time_nodes.tolist())
    load_cb = routing.RegisterUnaryTransitVector(demand)
    routing.SetArcCostEvaluatorOfAllVehicles(drive_cb)

    horizon = max(fleet.shift_end, int(block["due_end"].max())) + int(opt["max_late_min"]) + 240
    routing.AddDimension(time_cb, horizon, horizon, False, "Time")
    tdim = routing.GetDimensionOrDie("Time")
    routing.AddDimensionWithVehicleCapacity(load_cb, cap, [cap] * n_veh, False, "Load")
    ldim = routing.GetDimensionOrDie("Load")

    for v, tr in enumerate(trucks):
        s = routing.Start(v)
        tdim.CumulVar(s).SetRange(int(math.ceil(tr.free_at)), horizon)
        used = int(math.ceil((fleet.capacity - tr.load) / unit - 1e-9))
        ldim.CumulVar(s).SetValue(min(max(used, 0), cap))
        ldim.SlackVar(s).SetValue(0)
    for r in range(R0, J0):
        idx = manager.NodeToIndex(r)
        routing.AddDisjunction([idx], 0)
        ldim.SlackVar(idx).SetRange(0, cap)
    late_pen = int(opt["late_penalty_per_min"])
    max_late = int(opt["max_late_min"])
    for k, job in block.iterrows():
        idx = manager.NodeToIndex(J0 + k)
        earliest = int(job["earliest"])
        due_start = int(job["due_end"]) - int(job["service_min"])
        tdim.CumulVar(idx).SetRange(earliest, max(earliest, due_start + max_late))
        tdim.SetCumulVarSoftUpperBound(idx, max(earliest, due_start), late_pen)
        ldim.SlackVar(idx).SetValue(0)
        routing.AddDisjunction([idx], int(opt["drop_penalty"]))

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(int(time_limit_s * 1000))
    # The insertion-based LNS operators can run far past the time limit on
    # models with many optional reload visits; plain moves are plenty here.
    ops = params.local_search_operators
    for name in ("use_global_cheapest_insertion_path_lns", "use_local_cheapest_insertion_path_lns",
                 "use_relocate_path_global_cheapest_insertion_insert_unperformed",
                 "use_global_cheapest_insertion_expensive_chain_lns",
                 "use_local_cheapest_insertion_expensive_chain_lns",
                 "use_global_cheapest_insertion_close_nodes_lns",
                 "use_local_cheapest_insertion_close_nodes_lns",
                 "use_global_cheapest_insertion_visit_types_lns",
                 "use_local_cheapest_insertion_visit_types_lns"):
        if hasattr(ops, name):
            setattr(ops, name, optional_boolean_pb2.BOOL_FALSE)
    routing.CloseModelWithParameters(params)
    next_reload = iter(range(R0, J0))
    init = [[manager.NodeToIndex(next(next_reload) if x is None else J0 + x) for x in seq] for seq in greedy_seq]
    start = routing.ReadAssignmentFromRoutes(init, True)
    if start is not None:
        solution = routing.SolveFromAssignmentWithParameters(start, params)
    else:  # greedy plan not valid in the model (shouldn't happen); search from scratch
        solution = routing.SolveWithParameters(params)
    if solution is None:
        return None

    routes = []
    for v in range(n_veh):
        seq: list[int | None] = []
        index = solution.Value(routing.NextVar(routing.Start(v)))
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            seq.append(None if node < J0 else node - J0)
            index = solution.Value(routing.NextVar(index))
        # Reloads with no job after them are pointless; drop trailing ones.
        while seq and seq[-1] is None:
            seq.pop()
        routes.append(seq)
    return routes
