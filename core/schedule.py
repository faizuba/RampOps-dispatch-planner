"""Flight schedules: generate a synthetic ORD day or load a real one from CSV.

A row is one *turn*: an aircraft that arrives at a gate (STA) and leaves from the
same gate (STD). Times are minutes after local midnight.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .timeutil import fmt_hhmm, parse_flight_time

TURN_COLUMNS = [
    "turn_id", "airline", "arr_flight", "dep_flight", "origin", "destination",
    "aircraft_type", "category", "concourse", "gate", "sta", "std",
]
UPLOAD_REQUIRED = ["airline", "aircraft_type", "sta", "std"]
UPLOAD_OPTIONAL = ["arr_flight", "dep_flight", "origin", "destination", "gate", "concourse"]


@dataclass
class LoadResult:
    turns: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Gate assignment
# --------------------------------------------------------------------------
class GateBook:
    """Tracks gate occupancy so new flights only go where the gate is free."""

    def __init__(self, cfg: Config, buffer_min: int):
        self.cfg = cfg
        self.buffer = buffer_min
        self.busy: dict[str, list[tuple[int, int]]] = {g: [] for g in cfg.gates["gate"]}
        self.gates_by_concourse = {
            c: cfg.gates[cfg.gates["concourse"] == c] for c in cfg.concourse_ids
        }

    def clash(self, gate: str, sta: int, std: int) -> tuple[int, int, str | None] | None:
        """The first flight already on `gate` that a flight from sta to std would be too
        close to: they overlap, or leave less than the gate buffer between them. Returned
        as (sta, std, who), `who` being what book() was told; None if the gate is free."""
        for a, b, who in self.busy[gate]:
            if sta < b + self.buffer and a < std + self.buffer:
                return a, b, who
        return None

    def is_free(self, gate: str, sta: int, std: int) -> bool:
        return self.clash(gate, sta, std) is None

    def book(self, gate: str, sta: int, std: int, who: str | None = None) -> None:
        """Put a flight on the gate. `who` names it in clash(), e.g. "line 4 (UA100)"."""
        self.busy[gate].append((sta, std, who))

    def find(self, concourse: str, widebody: bool, sta: int, std: int) -> str | None:
        """Best-fit gate: free, size-compatible, and with the smallest idle gap
        before this flight (keeps gates packed). Narrowbodies avoid widebody
        gates unless nothing else is free."""
        cands = self.gates_by_concourse[concourse]
        tiers = [cands[cands["widebody"]]] if widebody else [
            cands[~cands["widebody"]], cands[cands["widebody"]]]
        for tier in tiers:
            best, best_gap = None, None
            for gate in tier["gate"]:
                if not self.is_free(gate, sta, std):
                    continue
                prev_end = max((b for a, b, _ in self.busy[gate] if b <= sta), default=-10_000)
                gap = sta - prev_end
                if best is None or gap < best_gap:
                    best, best_gap = gate, gap
            if best is not None:
                return best
        return None


def concourses_for_airline(cfg: Config, airline: str) -> list[str]:
    out = [c["id"] for c in cfg.concourses
           if any(op["airline"] == airline for op in c["operators"])]
    return out or cfg.concourse_ids


# --------------------------------------------------------------------------
# Synthetic schedule
# --------------------------------------------------------------------------
def _profile(cfg: Config, kind: str) -> tuple[np.ndarray, np.ndarray]:
    prof = cfg.airport["traffic_profile"][kind]
    hours = np.array([int(h) for h in prof])
    w = np.array([float(v) for v in prof.values()])
    return hours, w / w.sum()


def _concourse_quota(cfg: Config, n_turns: int) -> dict[str, int]:
    sizes = np.array([len(c["gates"]) * c.get("weight", 1.0) for c in cfg.concourses], dtype=float)
    raw = sizes / sizes.sum() * n_turns
    quota = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - quota))[: n_turns - quota.sum()]:
        quota[i] += 1
    return dict(zip(cfg.concourse_ids, quota.tolist(), strict=True))


def _flight_numbers(rng: np.random.Generator, airline: str, used: set[str]) -> tuple[str, str]:
    while True:
        base = int(rng.integers(100, 2900))
        arr, dep = f"{airline}{base}", f"{airline}{base + 1}"
        if arr not in used and dep not in used:
            used.update((arr, dep))
            return arr, dep


def _candidate(cfg: Config, rng: np.random.Generator, cdef: dict, used: set[str]) -> dict:
    ops = cdef["operators"]
    w = np.array([op["weight"] for op in ops], dtype=float)
    op = ops[rng.choice(len(ops), p=w / w.sum())]
    types = list(op["fleet"])
    tw = np.array(list(op["fleet"].values()), dtype=float)
    ac_type = types[rng.choice(len(types), p=tw / tw.sum())]
    ac = cfg.aircraft.loc[ac_type]
    wide = ac["category"] == "widebody"

    hours, probs = _profile(cfg, "long_haul" if wide else "short_haul")
    sta = int(rng.choice(hours, p=probs)) * 60 + int(rng.integers(0, 60))
    if wide:
        ground = int(ac["min_turn_min"] + rng.integers(60, 180))
    else:
        # Most turns are close to minimum; a tail sit longer between banks.
        ground = int(ac["min_turn_min"] + min(rng.gamma(1.6, 14), 150))
    ground = int(round(ground / 5) * 5)
    std = sta + ground

    info = cfg.airport.get("airlines", {}).get(op["airline"], {})
    pool = info.get("long_haul") if wide else info.get("domestic")
    pool = pool or info.get("domestic") or info.get("long_haul") or ["XXX"]
    arr_no, dep_no = _flight_numbers(rng, op["airline"], used)
    return {
        "airline": op["airline"], "arr_flight": arr_no, "dep_flight": dep_no,
        "origin": str(rng.choice(pool)), "destination": str(rng.choice(pool)),
        "aircraft_type": ac_type, "category": ac["category"], "concourse": cdef["id"],
        "sta": sta, "std": std,
    }


def generate_schedule(cfg: Config, n_turns: int = 300, seed: int = 7,
                      existing: pd.DataFrame | None = None, id_prefix: str = "T") -> pd.DataFrame:
    """Build a synthetic day of `n_turns` turns spread over concourses by gate
    count, timed by the hub-bank traffic profile, and gate-assigned.

    If `existing` turns are given, new flights only use gate time they leave free
    (used by the what-if simulator to add extra flights)."""
    rng = np.random.default_rng(seed)
    buffer = int(cfg.services["turnaround"]["gate_buffer_min"])
    last_std = cfg.day_end() - 30
    book = GateBook(cfg, buffer)
    used: set[str] = set()
    if existing is not None and len(existing):
        for r in existing.itertuples():
            book.book(r.gate, int(r.sta), int(r.std))
            used.update((r.arr_flight, r.dep_flight))

    rows = []
    for cdef in cfg.concourses:
        need = _concourse_quota(cfg, n_turns)[cdef["id"]]
        placed, attempts = 0, 0
        while placed < need and attempts < need * 25:
            attempts += 1
            cand = _candidate(cfg, rng, cdef, used)
            if cand["std"] > last_std:
                continue
            gate = book.find(cdef["id"], cand["category"] == "widebody", cand["sta"], cand["std"])
            if gate is None:
                continue
            book.book(gate, cand["sta"], cand["std"])
            cand["gate"] = gate
            rows.append(cand)
            placed += 1

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=TURN_COLUMNS)
    df = df.sort_values(["sta", "gate"]).reset_index(drop=True)
    df["turn_id"] = [f"{id_prefix}{i + 1:03d}" for i in range(len(df))]
    return df[TURN_COLUMNS]


# --------------------------------------------------------------------------
# Upload
# --------------------------------------------------------------------------
def template_csv(cfg: Config, n: int = 12, seed: int = 3) -> str:
    """A small example file in the upload format."""
    df = generate_schedule(cfg, n_turns=n, seed=seed)
    out = df[["airline", "arr_flight", "dep_flight", "origin", "destination",
              "aircraft_type", "gate", "sta", "std"]].copy()
    clock = lambda m: f"{int(m) // 60 % 24:02d}:{int(m) % 60:02d}"  # noqa: E731
    out["sta"] = df["sta"].map(clock)
    out["std"] = df["std"].map(clock)
    return out.to_csv(index=False)


def _gate_clash(gate: str, sta: int, std: int, other: tuple[int, int, str | None], buffer: int) -> str:
    """Why a gate given in the file can't really take this flight, naming the flight
    already there: "gate C5 overlaps line 2 (UA100), on the gate 08:00-08:50", or, when
    they don't overlap but are closer than turnaround.gate_buffer_min, how close they are."""
    a, b, who = other
    there = f"{who or 'another flight'}, on the gate {fmt_hhmm(a)}-{fmt_hhmm(b)}"
    if sta < b and a < std:
        return f"gate {gate} overlaps {there}"
    gap = sta - b if sta >= b else a - std
    return (f"gate {gate} leaves only {gap} min between this flight and {there} "
            f"(services.yaml turnaround.gate_buffer_min is {buffer})")


def load_schedule_csv(data: bytes | str, cfg: Config) -> LoadResult:
    """Read an uploaded flight file. Required columns: airline, aircraft_type,
    sta, std (HH:MM, or 12-hour like 8:05 PM). Optional: arr_flight, dep_flight,
    origin, destination, gate, concourse. Flights without a gate get one assigned,
    on the given concourse if there is one. A gate or concourse that can't be used
    (unknown, or too small for a widebody) is replaced, with a warning."""
    text = data.decode("utf-8-sig") if isinstance(data, bytes) else data
    raw = pd.read_csv(io.StringIO(text), dtype=str)
    # read_csv skips blank (or spaces-only) lines, so counting rows would point at
    # the wrong line after one. Each row's line in the file: the non-blank lines
    # after the header, splitting and skipping the way read_csv does.
    lines = re.split(r"\r\n|\r|\n", text)
    file_lines = [n for n, ln in enumerate(lines, start=1) if ln.strip(" \t")][1:]
    raw.columns = [c.strip().lower() for c in raw.columns]
    missing = [c for c in UPLOAD_REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    for c in UPLOAD_OPTIONAL:
        if c not in raw.columns:
            raw[c] = None
    # Spreadsheets leave stray spaces and lower case; codes are compared as upper case.
    for c in UPLOAD_REQUIRED + UPLOAD_OPTIONAL:
        raw[c] = raw[c].str.strip().replace("", None)
        if c not in ("sta", "std"):
            raw[c] = raw[c].str.upper()

    warnings: list[str] = []
    buffer = int(cfg.services["turnaround"]["gate_buffer_min"])
    book = GateBook(cfg, buffer)
    gate_lookup = cfg.gates.set_index("gate")
    wide_concourses = set(cfg.gates.loc[cfg.gates["widebody"], "concourse"])
    operators = {op["airline"] for c in cfg.concourses for op in c["operators"]}

    def by_airline(airline: str, line: int) -> list[str]:
        """The airline's concourses. An airline no concourse lists (a typo like UAL, or a
        carrier airport.json doesn't have) could get a gate anywhere, so say so."""
        if airline not in operators:
            warnings.append(f"line {line}: airline {airline} isn't an operator on any concourse in "
                            f"airport.json, so its gate can be on any concourse; add it to a concourse's "
                            f"operators to keep it where it parks")
        return concourses_for_airline(cfg, airline)

    rows, pending = [], []
    first_line: dict[str, int] = {}  # flight number -> line it first appeared on
    for i, r in raw.iterrows():
        line = file_lines[i]
        if pd.isna(r["aircraft_type"]):
            warnings.append(f"line {line}: no aircraft type, skipped")
            continue
        ac_type = r["aircraft_type"]
        if ac_type not in cfg.aircraft.index:
            warnings.append(f"line {line}: unknown aircraft type {ac_type!r}, skipped "
                            f"(add it to config/aircraft.csv)")
            continue
        try:
            sta, std = parse_flight_time(r["sta"]), parse_flight_time(r["std"])
        except ValueError as exc:
            warnings.append(f"line {line}: {exc}, skipped")
            continue
        if std <= sta:
            std += 1440  # departs after midnight
        if std <= sta:  # still not after the arrival, e.g. sta 25:00 and std 00:30
            warnings.append(f"line {line}: departs ({r['std']}) before it arrives ({r['sta']}), skipped")
            continue
        if std - sta > 20 * 60:
            warnings.append(f"line {line}: ground time over 20 h, skipped")
            continue
        airline = r["airline"]
        if pd.isna(airline):
            warnings.append(f"line {line}: no airline, skipped")
            continue
        # A schedule can really be this tight (a typo, or a plan that's already late), so
        # the flight is kept. But the simulator never pushes back before block-in plus the
        # minimum turn, so say up front why this flight will keep showing up late.
        min_turn = int(cfg.aircraft.loc[ac_type, "min_turn_min"])
        if std - sta < min_turn:
            warnings.append(f"line {line}: {std - sta} min on the ground is less than the {min_turn} min "
                            f"a {ac_type} needs to turn; kept, but even arriving on time it pushes back at least "
                            f"{min_turn - (std - sta)} min late")
        # A through flight can keep its number both ways, so only other lines count.
        numbers = list(dict.fromkeys(n for n in (r["arr_flight"], r["dep_flight"]) if pd.notna(n)))
        for no in numbers:
            if no in first_line:
                warnings.append(f"line {line}: flight {no} is also on line {first_line[no]}; kept both")
            else:
                first_line[no] = line
        row = {
            "airline": airline,
            "arr_flight": r["arr_flight"] if pd.notna(r["arr_flight"]) else f"{airline}A{i + 1}",
            "dep_flight": r["dep_flight"] if pd.notna(r["dep_flight"]) else f"{airline}D{i + 1}",
            "origin": r["origin"] if pd.notna(r["origin"]) else "",
            "destination": r["destination"] if pd.notna(r["destination"]) else "",
            "aircraft_type": ac_type,
            "category": cfg.aircraft.loc[ac_type, "category"],
            "sta": sta, "std": std,
            "_line": line,
            # How a gate clash warning names this flight: its line, and the flight numbers the file gave.
            "_who": f"line {line} ({'/'.join(numbers)})" if numbers else f"line {line}",
        }
        gate = str(r["gate"]).strip().upper() if pd.notna(r["gate"]) and str(r["gate"]).strip() else None
        known = gate is not None and gate in gate_lookup.index
        # A widebody physically doesn't fit a narrowbody gate, so that gate can't be kept as given.
        too_small = known and row["category"] == "widebody" and not bool(gate_lookup.loc[gate, "widebody"])
        if known and not too_small:
            row["gate"] = gate
            row["concourse"] = gate_lookup.loc[gate, "concourse"]
            other = book.clash(gate, sta, std)
            if other:
                warnings.append(f"line {line}: {_gate_clash(gate, sta, std, other, buffer)}; kept as given")
            book.book(gate, sta, std, row["_who"])
            rows.append(row)
        elif too_small:
            warnings.append(f"line {line}: gate {gate} is not a widebody gate, so it can't take a "
                            f"{ac_type}; assigning one")
            # Same concourse first, then the airline's others (B has no widebody gates at all).
            own = gate_lookup.loc[gate, "concourse"]
            row["_concourses"] = list(dict.fromkeys([own, *by_airline(airline, line)]))
            pending.append(row)
        else:
            if gate:
                warnings.append(f"line {line}: gate {gate} not in airport.json, assigning one")
            conc = r["concourse"] if pd.notna(r["concourse"]) else None
            if conc is None:
                row["_concourses"] = by_airline(airline, line)
            elif conc not in cfg.concourse_ids:
                warnings.append(f"line {line}: concourse {conc} not in airport.json, assigning one")
                row["_concourses"] = by_airline(airline, line)
            elif row["category"] == "widebody" and conc not in wide_concourses:
                # Same reason as a narrowbody gate above: nowhere on that concourse fits it.
                warnings.append(f"line {line}: concourse {conc} has no widebody gates, so it can't "
                                f"take a {ac_type}; assigning one")
                row["_concourses"] = by_airline(airline, line)
            else:
                row["_concourses"] = [conc]  # as given, even if that means no free gate
            pending.append(row)

    for row in sorted(pending, key=lambda x: x["sta"]):
        wide = row["category"] == "widebody"
        tried = row.pop("_concourses")
        for conc in tried:
            gate = book.find(conc, wide, row["sta"], row["std"])
            if gate:
                book.book(gate, row["sta"], row["std"], row["_who"])
                row["gate"], row["concourse"] = gate, conc
                rows.append(row)
                break
        else:
            # Say whether the gates were all busy or the concourses have none that fit.
            fits = [c for c in tried if not wide or c in wide_concourses]
            if fits:
                kind = "widebody gate" if wide else "gate"
                warnings.append(f"line {row['_line']}: no free {kind} on {', '.join(fits)}, skipped")
            else:
                warnings.append(f"line {row['_line']}: no widebody gates on {', '.join(tried)}, skipped")

    if not rows:
        raise ValueError("no usable flights in the file")
    df = pd.DataFrame(rows).sort_values(["sta", "gate"]).reset_index(drop=True)
    df["turn_id"] = [f"U{i + 1:03d}" for i in range(len(df))]
    df["sta"] = df["sta"].astype(int)
    df["std"] = df["std"].astype(int)
    return LoadResult(df[TURN_COLUMNS], warnings)


def flight_board(turns: pd.DataFrame) -> pd.DataFrame:
    """One row per movement (arrival or departure) for display."""
    arr = turns.assign(kind="Arrival", flight=turns["arr_flight"], station=turns["origin"], time=turns["sta"])
    dep = turns.assign(kind="Departure", flight=turns["dep_flight"], station=turns["destination"], time=turns["std"])
    board = pd.concat([arr, dep], ignore_index=True).sort_values(["time", "gate"])
    return board[["time", "kind", "flight", "airline", "station", "aircraft_type",
                  "category", "concourse", "gate", "turn_id"]].reset_index(drop=True)


def movements_per_hour(turns: pd.DataFrame, first_hour: int = 4, last_hour: int = 24) -> pd.DataFrame:
    """Arrivals and departures by clock hour: hour, arrivals, departures.

    Covers first_hour to last_hour, stretched to take in any flight outside
    them (an uploaded 01:00 arrival, or a departure after midnight as hour 25)."""
    arr = (turns["sta"] // 60).astype(int)
    dep = (turns["std"] // 60).astype(int)
    if len(turns):
        first_hour = min(first_hour, int(arr.min()))
        last_hour = max(last_hour, int(dep.max()))
    hours = range(first_hour, last_hour + 1)
    return pd.DataFrame({
        "hour": list(hours),
        "arrivals": arr.value_counts().reindex(hours, fill_value=0).to_numpy(),
        "departures": dep.value_counts().reindex(hours, fill_value=0).to_numpy(),
    })
