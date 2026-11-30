"""What-if simulation of a day on the ramp, with delay propagation.

Flights are processed in the order they reach the gate (an event queue keyed by
block-in time). For each turn:

  1. Actual arrival = STA + a random inbound delay (by delay level).
  2. Block-in waits for the gate (previous aircraft pushed back + buffer), for a
     ramp crew to marshal it in, and for any lightning ramp closure to end.
  3. Fuel and catering trucks are dispatched first come, first served.
     Widebodies on hydrant fuel don't need a truck.
  4. Ramp crew is booked for the departure (bag loading + pushback) from that
     concourse's on-duty pool.
  5. Pushback = the latest of STD, minimum turn time, fueling done, catering
     done and crew ready, and never inside a lightning closure. A late pushback
     holds the gate, which can delay the next arrival there.

The binding constraint is recorded as the delay cause.
"""

from __future__ import annotations

import heapq
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .routing import JOB_COLUMNS, DispatchResult, GreedyDispatcher, avoid_closures, fleet_from_config, make_job
from .schedule import generate_schedule
from .staffing import HORIZON_MIN, minute_supply
from .timeutil import parse_hhmm

CREW_SEARCH_MIN = 360

CAUSE_ON_TIME = "On time"
CAUSE_INBOUND = "Late inbound"
CAUSE_GATE = "Gate occupied"
CAUSE_FUEL = "Fueling"
CAUSE_CATERING = "Catering"
CAUSE_CREW = "Ramp crew"
CAUSE_LIGHTNING = "Lightning closure"
CAUSE_TURN = "Turn time"
CAUSES = [CAUSE_INBOUND, CAUSE_GATE, CAUSE_TURN, CAUSE_FUEL, CAUSE_CATERING, CAUSE_CREW, CAUSE_LIGHTNING]


@dataclass
class Scenario:
    fuel_trucks: int | None = None        # None = fleet size from services.yaml
    catering_trucks: int | None = None
    crew_pct: float = 100.0               # % of rostered crew who show up
    extra_flights: int = 0
    delay_level: str = "typical"
    lightning: bool = False
    lightning_start: int = 16 * 60
    lightning_duration: int = 45
    seed: int = 1

    def closures(self) -> list[tuple[int, int]]:
        if not self.lightning or self.lightning_duration <= 0:
            return []
        return [(int(self.lightning_start), int(self.lightning_start + self.lightning_duration))]

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class SimResult:
    scenario: Scenario
    flights: pd.DataFrame
    fuel: DispatchResult
    catering: DispatchResult
    crew: pd.DataFrame            # per concourse: scheduled / busy / idle hours
    crew_timeline: pd.DataFrame   # concourse, minute bin, on duty, working
    closures: list = field(default_factory=list)


class CrewPool:
    """Minute-by-minute crew on duty vs. working, per concourse."""

    def __init__(self, supply: dict[str, np.ndarray], closures):
        self.supply = {k: v.astype(int).copy() for k, v in supply.items()}
        for a, b in closures:  # nobody works the ramp during lightning
            for arr in self.supply.values():
                arr[max(0, a):min(HORIZON_MIN, b)] = 0
        self.used = {k: np.zeros(HORIZON_MIN, dtype=int) for k in self.supply}

    def book(self, conc: str, earliest: float, duration: int, crew: int) -> tuple[int, bool]:
        """Book `crew` agents for `duration` minutes at the first time >= earliest
        they're all free. Returns (start, found). If no slot opens within
        CREW_SEARCH_MIN, the task runs at `earliest` on overtime (found=False)."""
        start = int(np.ceil(earliest))
        start = min(max(start, 0), HORIZON_MIN - duration - 1)
        sup, use = self.supply[conc], self.used[conc]
        s = start
        limit = min(start + CREW_SEARCH_MIN, HORIZON_MIN - duration - 1)
        while s <= limit:
            free = sup[s:s + duration] - use[s:s + duration]
            bad = np.flatnonzero(free < crew)
            if bad.size == 0:
                use[s:s + duration] += crew
                return s, True
            s += int(bad[0]) + 1
        use[start:start + duration] += crew
        return start, False


def _arrival_delays(n: int, level: dict, rng: np.random.Generator) -> np.ndarray:
    late = rng.random(n) < float(level["p_late"])
    normal = rng.integers(int(level["early_min"]), int(level["late_jitter_min"]) + 1, size=n)
    mean = float(level["mean_late_min"])
    big = rng.exponential(mean, size=n) + 5 if mean > 0 else np.zeros(n)
    return np.where(late, np.round(big), normal).astype(int)


def simulate(turns: pd.DataFrame, cfg: Config, roster: pd.DataFrame, scenario: Scenario) -> SimResult:
    rng = np.random.default_rng(scenario.seed)
    ta = cfg.services["turnaround"]
    rc = cfg.services["ramp_crew"]
    buffer = int(ta["gate_buffer_min"])
    lead, push_min = int(rc["arrival_lead_min"]), int(rc["pushback_min"])
    fuel_before = int(cfg.services["fueling"]["finish_before_std_min"])
    fuel_after = int(cfg.services["fueling"]["start_after_block_in_min"])
    cat_before = int(cfg.services["catering"]["finish_before_std_min"])
    closures = scenario.closures()

    turns = turns.copy()
    if scenario.extra_flights > 0:
        extra = generate_schedule(cfg, scenario.extra_flights, seed=scenario.seed + 991,
                                  existing=turns, id_prefix="X")
        turns = pd.concat([turns, extra], ignore_index=True)
    turns = turns.sort_values(["sta", "gate"]).reset_index(drop=True)

    levels = cfg.services["simulation"]["delay_levels"]
    level = levels.get(scenario.delay_level, levels["none"])
    delay_in = _arrival_delays(len(turns), level, rng)

    crew = CrewPool(minute_supply(roster, cfg.concourse_ids, scenario.crew_pct), closures)
    fuel_d = GreedyDispatcher(cfg, fleet_from_config(cfg, "fueling", scenario.fuel_trucks), closures)
    cat_d = GreedyDispatcher(cfg, fleet_from_config(cfg, "catering", scenario.catering_trucks), closures)
    ac = cfg.aircraft

    # Event queue: one head-of-line flight per gate, keyed by earliest block-in.
    queues = {g: list(grp.index) for g, grp in turns.groupby("gate", sort=False)}
    heap: list[tuple[float, int, int]] = []
    for g, q in queues.items():
        i = q.pop(0)
        heapq.heappush(heap, (turns.at[i, "sta"] + delay_in[i], i, i))
    gate_free: dict[str, float] = {}

    out = [None] * len(turns)
    fuel_jobs, cat_jobs = [], []
    while heap:
        _, _, i = heapq.heappop(heap)
        t = turns.loc[i]
        a = ac.loc[t["aircraft_type"]]
        sta, std = float(t["sta"]), float(t["std"])
        act_arr = sta + delay_in[i]
        free = gate_free.get(t["gate"], -1e9)
        block_in, why_in = act_arr, CAUSE_INBOUND
        if free > block_in:
            block_in, why_in = free, CAUSE_GATE
        moved = avoid_closures(block_in, 1, closures)
        if moved > block_in:
            block_in, why_in = moved, CAUSE_LIGHTNING

        # Ramp crew marshals the aircraft in and unloads bags.
        n_crew = int(a["ramp_crew"])
        unload = int(a["bag_unload_min"]) + lead
        arr_start, ok_arr = crew.book(t["concourse"], block_in - lead, unload, n_crew)
        if arr_start + lead > block_in:
            block_in, why_in = arr_start + lead, CAUSE_CREW
        arr_end = arr_start + unload

        # Fuel
        fjob = make_job(t, cfg, "fueling", block_in)
        if fjob is None:  # hydrant
            f_start = avoid_closures(block_in + fuel_after, int(a["fuel_min"]), closures)
            f_end, f_truck = f_start + int(a["fuel_min"]), "hydrant"
        else:
            stop = fuel_d.assign(fjob)
            fuel_jobs.append(fjob)
            f_start, f_end, f_truck = stop["start"], stop["end"], stop["truck"]
        # Catering
        cjob = make_job(t, cfg, "catering", block_in)
        stop = cat_d.assign(cjob)
        cat_jobs.append(cjob)
        c_start, c_end, c_truck = stop["start"], stop["end"], stop["truck"]

        # Departure crew: load bags, then push back.
        load = int(a["bag_load_min"])
        dep_start, ok_dep = crew.book(t["concourse"], max(std - load, arr_end), load + push_min, n_crew)
        crew_ready = dep_start + load

        cands = {
            CAUSE_TURN: block_in + int(a["min_turn_min"]),
            CAUSE_FUEL: f_end + fuel_before,
            CAUSE_CATERING: c_end + cat_before,
            CAUSE_CREW: crew_ready,
        }
        ready = max(cands.values())
        pushback = max(std, ready)
        cause = max(cands, key=cands.get) if ready > std else CAUSE_ON_TIME
        moved = avoid_closures(pushback, 1, closures)
        if moved > pushback:
            pushback, cause = moved, CAUSE_LIGHTNING
        if cause == CAUSE_TURN:
            cause = why_in  # the turn ran long because block-in was late; say why
        delay = pushback - std
        if delay <= ta["on_time_threshold_min"]:
            cause = CAUSE_ON_TIME
        elif any(a < pushback and b > min(act_arr, std - 60) for a, b in closures):
            cause = CAUSE_LIGHTNING  # the turn overlapped the closure; knock-on effects count too

        out[i] = {
            **t.to_dict(),
            "arr_delay": int(delay_in[i]), "act_arr": act_arr, "block_in": block_in,
            "gate_hold_min": max(0.0, block_in - act_arr),
            "fuel_truck": f_truck, "fuel_start": f_start, "fuel_end": f_end,
            "catering_truck": c_truck, "catering_start": c_start, "catering_end": c_end,
            "crew_arrival_start": arr_start, "crew_ready": crew_ready,
            "crew_overtime": not (ok_arr and ok_dep),
            "ready": ready, "pushback": pushback, "dep_delay": delay,
            "on_time": delay <= ta["on_time_threshold_min"],
            "within_15": delay <= ta["d15_threshold_min"],
            "cause": cause,
        }
        gate_free[t["gate"]] = pushback + buffer
        q = queues[t["gate"]]
        if q:
            j = q.pop(0)
            key = max(turns.at[j, "sta"] + delay_in[j], pushback + buffer)
            heapq.heappush(heap, (key, j, j))

    flights = pd.DataFrame(out)
    # Name the columns: the list is empty when no flight needs that truck.
    fuel_res = fuel_d.finish(pd.DataFrame(fuel_jobs, columns=JOB_COLUMNS), method="greedy (live)")
    cat_res = cat_d.finish(pd.DataFrame(cat_jobs, columns=JOB_COLUMNS), method="greedy (live)")
    crew_df, crew_tl = _crew_tables(crew, cfg)
    return SimResult(scenario, flights, fuel_res, cat_res, crew_df, crew_tl, closures)


def _crew_tables(crew: CrewPool, cfg: Config, bin_min: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, tl = [], []
    t0, t1 = cfg.chart_range()
    for conc in cfg.concourse_ids:
        sup, use = crew.supply[conc], crew.used[conc]
        rows.append({
            "concourse": conc,
            "scheduled_h": sup.sum() / 60,
            "working_h": np.minimum(use, sup).sum() / 60,
            "idle_h": np.clip(sup - use, 0, None).sum() / 60,
            "overtime_h": np.clip(use - sup, 0, None).sum() / 60,
        })
        for b in range(t0 - t0 % bin_min, t1, bin_min):
            tl.append({"concourse": conc, "bin_start": b,
                       "on_duty": float(sup[b:b + bin_min].mean()),
                       "working": float(use[b:b + bin_min].mean())})
    df = pd.DataFrame(rows)
    df["utilization"] = np.where(df["scheduled_h"] > 0, df["working_h"] / df["scheduled_h"], 0.0)
    return df, pd.DataFrame(tl)


def scenario_from_ui(cfg: Config, **kw) -> Scenario:
    sim = cfg.services["simulation"]
    kw.setdefault("delay_level", sim["default_delay_level"])
    kw.setdefault("lightning_start", parse_hhmm(sim["lightning"]["default_start"]))
    kw.setdefault("lightning_duration", int(sim["lightning"]["default_duration_min"]))
    return Scenario(**kw)
