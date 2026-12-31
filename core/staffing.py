"""Ramp crew demand, roster coverage and an optimal-roster suggestion.

Each turn creates two crew tasks:
  * arrival   - meet the aircraft and unload bags  [STA - lead, STA + bag_unload]
  * departure - load bags and push back            [STD - bag_load, STD + pushback]
Each task needs `ramp_crew` agents (from aircraft.csv).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import Config
from .timeutil import fmt_hhmm, parse_hhmm

HORIZON_MIN = 30 * 60  # arrays cover 00:00 to 06:00 the next day


def crew_tasks(turns: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rc = cfg.services["ramp_crew"]
    lead, push = int(rc["arrival_lead_min"]), int(rc["pushback_min"])
    ac = cfg.aircraft
    rows = []
    for t in turns.itertuples():
        a = ac.loc[t.aircraft_type]
        crew = int(a["ramp_crew"])
        rows.append((t.turn_id, t.concourse, t.gate, "arrival",
                     int(t.sta) - lead, int(t.sta) + int(a["bag_unload_min"]), crew))
        rows.append((t.turn_id, t.concourse, t.gate, "departure",
                     int(t.std) - int(a["bag_load_min"]), int(t.std) + push, crew))
    return pd.DataFrame(rows, columns=["turn_id", "concourse", "gate", "kind", "start", "end", "crew"])


def minute_demand(tasks: pd.DataFrame, by: str = "concourse") -> dict[str, np.ndarray]:
    """Crew needed at each minute of the day, per concourse (or gate)."""
    out: dict[str, np.ndarray] = {}
    for key, grp in tasks.groupby(by):
        arr = np.zeros(HORIZON_MIN + 1, dtype=int)
        np.add.at(arr, grp["start"].clip(0, HORIZON_MIN).to_numpy(), grp["crew"].to_numpy())
        np.add.at(arr, grp["end"].clip(0, HORIZON_MIN).to_numpy(), -grp["crew"].to_numpy())
        out[str(key)] = np.cumsum(arr)[:HORIZON_MIN]
    return out


def _shift_span(start, end) -> tuple[int, int]:
    """A roster shift's start and end in minutes. An end at or before the start
    means the shift runs past midnight: 22:00-06:00 -> (1320, 1800)."""
    s, e = parse_hhmm(start), parse_hhmm(end)
    if e <= s:
        e += 1440
    return s, e


# The roster repeats every day. Besides today's run of a shift, the arrays can also hold
# yesterday's (a shift past midnight is still on duty when the day starts) and tomorrow's
# (an early shift starts before 06:00 the next morning, where the arrays end).
DAY_OFFSETS = (-1440, 0, 1440)


def minute_supply(roster: pd.DataFrame, groups: list[str], pct: float = 100.0) -> dict[str, np.ndarray]:
    """Scheduled crew on duty at each minute, per concourse.

    Counts every run of each shift that falls in the arrays, so a 22:00-06:00 night
    shift is on duty 00:00-06:00 (yesterday's run) and from 22:00 on (today's)."""
    out = {g: np.zeros(HORIZON_MIN, dtype=int) for g in groups}
    for r in roster.itertuples():
        g = str(r.concourse)
        if g not in out:
            continue
        s, e = _shift_span(r.start, r.end)
        head = int(math.floor(int(r.headcount) * pct / 100.0 + 1e-9))
        for offset in DAY_OFFSETS:
            a, b = max(0, s + offset), min(HORIZON_MIN, e + offset)
            if a < b:  # check first: a negative end would slice from the far end of the array
                out[g][a:b] += head
    return out


def coverage(turns: pd.DataFrame, roster: pd.DataFrame, cfg: Config,
             bin_min: int = 30, by: str = "concourse") -> pd.DataFrame:
    """Long table: group, bin_start, demand (peak crew needed in the bin),
    scheduled (fewest crew on duty in the bin), gap = scheduled - demand.

    by='gate' shows per-gate demand; scheduled crew is then the concourse
    pool, so the gap column is only filled for by='concourse'."""
    tasks = crew_tasks(turns, cfg)
    t0, t1 = cfg.chart_range()
    bins = list(range(t0 - t0 % bin_min, t1, bin_min))
    demand = minute_demand(tasks, by=by)
    rows = []
    if by == "concourse":
        groups = [c for c in cfg.concourse_ids if c in demand or c in set(roster["concourse"])]
        supply = minute_supply(roster, groups)
        for g in groups:
            d = demand.get(g, np.zeros(HORIZON_MIN, dtype=int))
            s = supply[g]
            for b in bins:
                dm, sc = int(d[b:b + bin_min].max()), int(s[b:b + bin_min].min())
                rows.append((g, b, dm, sc, sc - dm))
        return pd.DataFrame(rows, columns=["group", "bin_start", "demand", "scheduled", "gap"])
    for g, d in demand.items():
        for b in bins:
            rows.append((g, b, int(d[b:b + bin_min].max()), np.nan, np.nan))
    return pd.DataFrame(rows, columns=["group", "bin_start", "demand", "scheduled", "gap"])


def short_staffed(cov: pd.DataFrame) -> pd.DataFrame:
    """Bins where scheduled crew is below demand."""
    out = cov[cov["gap"] < 0].copy()
    out["short_by"] = -out["gap"]
    out["time"] = out["bin_start"].map(fmt_hhmm)
    return out.sort_values(["short_by", "bin_start"], ascending=[False, True])


def coverage_gaps(turns: pd.DataFrame, roster: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Every stretch of the day when a concourse has fewer agents on shift than
    it needs, to the minute: concourse, start, end and the worst shortfall.

    Unlike `coverage`, this covers the whole day rather than the chart range."""
    demand = minute_demand(crew_tasks(turns, cfg))
    supply = minute_supply(roster, cfg.concourse_ids)
    rows = []
    for conc in cfg.concourse_ids:
        if conc not in demand:
            continue
        short = demand[conc] - supply[conc]
        # Pad with False so each stretch has both an edge where it starts and one where it ends.
        edges = np.flatnonzero(np.diff(np.concatenate(([False], short > 0, [False])).astype(int)))
        for start, end in zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True):
            rows.append((conc, start, end, int(short[start:end].max())))
    return pd.DataFrame(rows, columns=["concourse", "start", "end", "short_by"])


def suggest_roster(turns: pd.DataFrame, cfg: Config, shift_len_min: int = 510,
                   step_min: int = 30, earliest: str = "04:00", latest: str = "16:30",
                   time_limit_s: float = 10.0) -> pd.DataFrame:
    """Fewest crew per concourse whose shifts cover peak demand in every
    15-minute bin they can reach. Integer program solved with OR-Tools CP-SAT.

    Shifts are `shift_len_min` long and may start every `step_min` minutes
    between `earliest` and `latest`. Demand outside every possible shift (late
    flights, when shifts are short) is left uncovered; check the result with
    `coverage_gaps`."""
    from ortools.sat.python import cp_model

    tasks = crew_tasks(turns, cfg)
    demand = minute_demand(tasks)
    starts = list(range(parse_hhmm(earliest), parse_hhmm(latest) + 1, step_min))
    bin_len = 15
    rows = []
    for conc in cfg.concourse_ids:
        d = demand.get(conc)
        if d is None or d.max() == 0:
            continue
        need = {b: int(d[b:b + bin_len].max()) for b in range(0, HORIZON_MIN, bin_len) if d[b:b + bin_len].max() > 0}
        model = cp_model.CpModel()
        ub = int(d.max())
        x = {s: model.NewIntVar(0, ub, f"x{s}") for s in starts}
        for b, n in need.items():
            covering = [x[s] for s in starts if _covers(s, shift_len_min, b, bin_len)]
            if covering:
                model.Add(sum(covering) >= n)
        # Fewest people; tie-break toward fewer distinct shift starts.
        used = {s: model.NewBoolVar(f"u{s}") for s in starts}
        for s in starts:
            model.Add(x[s] <= ub * used[s])
        model.Minimize(100 * sum(x.values()) + sum(used.values()))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit_s
        solver.parameters.num_workers = 4
        status = solver.Solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            continue
        k = 1
        for s in starts:
            n = solver.Value(x[s])
            if n:
                rows.append({"concourse": conc, "shift": f"{conc}-{k}",
                             "start": fmt_hhmm(s), "end": _clock(s + shift_len_min), "headcount": n})
                k += 1
    return pd.DataFrame(rows, columns=["concourse", "shift", "start", "end", "headcount"])


def _covers(start: int, length: int, slot: int, slot_len: int) -> bool:
    """True if a shift starting at `start` and lasting `length` minutes is on duty for
    the whole slot [slot, slot + slot_len) on some day's run: the same runs as
    minute_supply, so a 16:30 shift of 8.5 h covers 00:00-01:00 this morning."""
    return any(start + offset <= slot and slot + slot_len <= start + length + offset
               for offset in DAY_OFFSETS)


def _clock(m: int) -> str:
    """Roster-style clock: past midnight shown as 24:xx so files stay sortable."""
    return f"{m // 60:02d}:{m % 60:02d}"


def roster_hours(roster: pd.DataFrame) -> float:
    total = 0.0
    for r in roster.itertuples():
        s, e = _shift_span(r.start, r.end)
        total += (e - s) * int(r.headcount) / 60
    return total
