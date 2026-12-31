"""Load the airport, aircraft, service and roster files from config/."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from .geo import MPH_TO_M_PER_MIN, Airfield, haversine_m, layout_gates
from .timeutil import parse_hhmm

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"

AIRCRAFT_COLUMNS = [
    "type", "name", "category", "seats", "fuel_uplift_gal", "fuel_source",
    "catering_units", "ramp_crew", "min_turn_min", "fuel_min", "catering_min",
    "bag_unload_min", "bag_load_min",
]
AIRCRAFT_CATEGORIES = ("regional", "narrowbody", "widebody")
# aircraft.csv number columns and their smallest allowed value. Crew, seats and
# minutes are whole numbers (the code counts them with int()); fuel and catering
# amounts may have decimals.
AIRCRAFT_WHOLE_NUMBERS = {
    "seats": 1, "ramp_crew": 1, "min_turn_min": 1, "fuel_min": 0, "catering_min": 0,
    "bag_unload_min": 0, "bag_load_min": 0,
}
AIRCRAFT_AMOUNTS = {"fuel_uplift_gal": 0, "catering_units": 0}
ROSTER_COLUMNS = ["concourse", "shift", "start", "end", "headcount"]
# Longest roster shift accepted. Anything longer is almost always a typo (04:30-04:00
# for 04:30-14:00 reads as 23.5 hours, because an end before the start means the next day).
MAX_SHIFT_HOURS = 16
SERVICES = ("fueling", "catering")

# Every services.yaml setting the code needs, and its smallest allowed value.
# CLOCK and TEXT mark settings that aren't plain numbers.
CLOCK, TEXT = "clock", "text"
_TRUCK_SETTINGS = {
    "vehicle_name": TEXT, "depot": TEXT, "fleet_size": 1, "capacity": 1, "reload_min": 0,
    "start_after_block_in_min": 0, "finish_before_std_min": 0,
}
SERVICE_SETTINGS = {
    "day": {"end": CLOCK, "chart_start": CLOCK, "chart_end": CLOCK},
    "turnaround": {"gate_buffer_min": 0, "on_time_threshold_min": 0, "d15_threshold_min": 0},
    "ramp_crew": {"arrival_lead_min": 0, "pushback_min": 0, "overtime_callin_min": 0},
    "fueling": _TRUCK_SETTINGS,
    "catering": _TRUCK_SETTINGS,
    "optimizer": {"time_limit_s": 1, "late_penalty_per_min": 0, "max_late_min": 0, "drop_penalty": 0},
    "simulation": {"default_delay_level": TEXT},
}
DELAY_LEVEL_SETTINGS = {"label": TEXT, "p_late": 0, "mean_late_min": 0, "early_min": None, "late_jitter_min": None}


class ConfigError(ValueError):
    """A config file is missing or has a mistake. The message says where."""


@dataclass
class Config:
    airport: dict
    aircraft: pd.DataFrame     # indexed by type
    services: dict
    roster: pd.DataFrame
    airfield: Airfield
    fingerprint: str           # changes whenever any config file changes

    # ---- convenience ---------------------------------------------------
    @property
    def code(self) -> str:
        return self.airport["code"]

    @property
    def concourses(self) -> list[dict]:
        return self.airport["concourses"]

    @property
    def concourse_ids(self) -> list[str]:
        return [c["id"] for c in self.concourses]

    @property
    def gates(self) -> pd.DataFrame:
        return self.airfield.gates

    def day_end(self) -> int:
        return parse_hhmm(self.services["day"]["end"])

    def chart_range(self) -> tuple[int, int]:
        d = self.services["day"]
        return parse_hhmm(d["chart_start"]), parse_hhmm(d["chart_end"])

    def airline_name(self, code: str) -> str:
        return self.airport.get("airlines", {}).get(code, {}).get("name", code)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@contextmanager
def _reading(name: str):
    """Turn any error while reading a file into a ConfigError that names it."""
    try:
        yield
    except ConfigError:
        raise
    except FileNotFoundError as exc:
        raise ConfigError(f"{name} is missing from the config folder") from exc
    except KeyError as exc:
        raise ConfigError(f"{name}: missing {exc}") from exc
    except (AttributeError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ConfigError(f"{name}: {exc}") from exc


def _check_setting(where: str, value, kind) -> None:
    """`kind` is CLOCK, TEXT, the smallest allowed number, or None for any number."""
    if value is None:
        raise ConfigError(f"services.yaml: {where} is missing")
    if kind == TEXT:
        return
    if kind == CLOCK:
        try:
            parse_hhmm(value)
        except ValueError as exc:
            raise ConfigError(f"services.yaml: {where} should be a time like HH:MM, got {value!r}") from exc
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"services.yaml: {where} must be a number, got {value!r}")
    if kind is not None and value < kind:
        raise ConfigError(f"services.yaml: {where} must be at least {kind}, got {value}")


def _check_ends_after_start(where: str, start, end) -> None:
    """Clock ranges in services.yaml don't wrap past midnight: "00:30" is the start of
    the day, so a range that runs late has to say "24:30"."""
    if parse_hhmm(end) <= parse_hhmm(start):
        raise ConfigError(f"services.yaml: {where} ends at {end}, which isn't after it starts ({start}). "
                          f"Write times after midnight as 24:xx: 00:30 the next morning is 24:30")


def _check_section(where: str, section, settings: dict) -> None:
    if not isinstance(section, dict):
        raise ConfigError(f"services.yaml: the {where} section is missing")
    for key, kind in settings.items():
        _check_setting(f"{where}.{key}", section.get(key), kind)


def validate_services(services: dict) -> None:
    if not isinstance(services, dict):
        raise ConfigError("services.yaml is empty")
    for name, settings in SERVICE_SETTINGS.items():
        _check_section(name, services.get(name), settings)
    day = services["day"]
    _check_ends_after_start("the chart range (day.chart_start to day.chart_end)", day["chart_start"], day["chart_end"])
    for svc in SERVICES:
        shift = services[svc].get("shift")
        if not isinstance(shift, list) or len(shift) != 2:
            raise ConfigError(f"services.yaml: {svc}.shift must be [start, end]")
        for value in shift:
            _check_setting(f"{svc}.shift", value, CLOCK)
        # A shift ending before it starts used to load, and the KPIs page showed
        # negative truck utilization.
        _check_ends_after_start(f"{svc}.shift", *shift)
    sim = services["simulation"]
    _check_section("simulation.lightning", sim.get("lightning"),
                   {"default_start": CLOCK, "default_duration_min": 1})
    levels = sim.get("delay_levels")
    if not isinstance(levels, dict) or not levels:
        raise ConfigError("services.yaml: the simulation.delay_levels section is missing")
    for name, level in levels.items():
        where = f"simulation.delay_levels.{name}"
        _check_section(where, level, DELAY_LEVEL_SETTINGS)
        # Both of these used to load fine: p_late 25 (meant as 25%) made every flight
        # late, and early_min above late_jitter_min crashed the what-if simulator.
        if level["p_late"] > 1:
            raise ConfigError(f"services.yaml: {where}.p_late is the share of flights that arrive late, "
                              f"from 0 to 1 (0.25 = 25%), got {level['p_late']}")
        if level["early_min"] > level["late_jitter_min"]:
            raise ConfigError(f"services.yaml: {where}: early_min ({level['early_min']}) can't be later than "
                              f"late_jitter_min ({level['late_jitter_min']}); flights that aren't late arrive "
                              f"between the two")
    if sim["default_delay_level"] not in levels:
        raise ConfigError(f"services.yaml: default_delay_level {sim['default_delay_level']} "
                          f"isn't one of {list(levels)}")


def shift_problem(start, end) -> str | None:
    """Why a roster shift from `start` to `end` can't be used, or None if it can.

    An end at or before the start means the shift runs past midnight (22:00-06:00, as in
    core.staffing._shift_span). So a shift that starts and ends at the same time would
    quietly count as 24 hours on duty, and 04:30-04:00 as 23.5 hours, making the crew
    charts look fully covered. Used for crew_roster.csv and the roster editor."""
    for value in (start, end):
        try:
            parse_hhmm(value)
        except ValueError:
            return f"shift times should look like HH:MM, got {value!r}"
    s, e = parse_hhmm(start), parse_hhmm(end)
    if e <= s:
        e += 1440
    if e - s > MAX_SHIFT_HOURS * 60:
        length = e - s
        why = "starts and ends at the same time" if length % 1440 == 0 else f"is {length // 60}h{length % 60:02d} long"
        return (f"shift {start}-{end} {why}; shifts can be at most {MAX_SHIFT_HOURS} hours "
                f"(an end at or before the start means the next day)")
    return None


def validate_roster(roster: pd.DataFrame, concourse_ids: list[str]) -> None:
    for line, r in enumerate(roster.itertuples(), start=2):  # the header is line 1
        if r.concourse not in concourse_ids:
            raise ConfigError(f"crew_roster.csv line {line}: concourse {r.concourse} isn't in airport.json")
        problem = shift_problem(r.start, r.end)
        if problem:
            raise ConfigError(f"crew_roster.csv line {line}: {problem}")


def load_aircraft(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in AIRCRAFT_COLUMNS if c not in df.columns]
    if missing:
        raise ConfigError(f"{path.name} is missing columns: {missing}")
    df["type"] = df["type"].astype(str).str.strip()
    df["fuel_source"] = df["fuel_source"].astype(str).str.strip().str.lower()
    bad = set(df["fuel_source"]) - {"truck", "hydrant"}
    if bad:
        raise ConfigError(f"{path.name}: fuel_source must be truck or hydrant, got {bad}")
    if df["type"].duplicated().any():
        raise ConfigError(f"{path.name}: duplicate aircraft types")
    # A typo here doesn't crash anything: 'Widebody' would quietly park a 787 at a
    # narrowbody gate. So spell out the allowed values.
    df["category"] = df["category"].fillna("").astype(str).str.strip().str.lower()
    for line, (ac_type, category) in enumerate(zip(df["type"], df["category"], strict=True), start=2):
        if category not in AIRCRAFT_CATEGORIES:
            raise ConfigError(f"{path.name} line {line} ({ac_type}): category must be one of "
                              f"{', '.join(AIRCRAFT_CATEGORIES)}, got {category!r}")
    for col, smallest in {**AIRCRAFT_WHOLE_NUMBERS, **AIRCRAFT_AMOUNTS}.items():
        whole = col in AIRCRAFT_WHOLE_NUMBERS
        numbers = pd.to_numeric(df[col], errors="coerce")
        for line, (ac_type, raw, number) in enumerate(zip(df["type"], df[col], numbers, strict=True), start=2):
            shown = "" if pd.isna(raw) else str(raw).strip()
            where = f"{path.name} line {line} ({ac_type}): {col}"
            if pd.isna(number) or (whole and number % 1 != 0):
                raise ConfigError(f"{where} must be {'a whole number' if whole else 'a number'}, got {shown!r}")
            if number < smallest:
                raise ConfigError(f"{where} must be at least {smallest}, got {shown}")
        df[col] = numbers.astype(int) if whole else numbers
    return df.set_index("type", drop=False)


def load_roster(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"start": str, "end": str})
    missing = [c for c in ROSTER_COLUMNS if c not in df.columns]
    if missing:
        raise ConfigError(f"{path.name} is missing columns: {missing}")
    df["concourse"] = df["concourse"].astype(str).str.strip()
    headcount = pd.to_numeric(df["headcount"], errors="coerce")
    bad = headcount.isna() | (headcount < 0) | (headcount % 1 != 0)
    if bad.any():
        line = int(bad.to_numpy().argmax()) + 2
        raise ConfigError(f"{path.name} line {line}: headcount must be a whole number, 0 or more")
    df["headcount"] = headcount.astype(int)
    return df[ROSTER_COLUMNS]


def _is_lat_lon(value) -> bool:
    """True for a pair of numbers like [41.98, -87.905] (not text, not True/False)."""
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value))


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# Everything on the airfield sits within a few km of airport.json's "center" (ORD's fuel farm
# is the farthest, 1.6 km out). A point farther than this is a typo in the degrees or a
# [lon, lat] written the wrong way round, which used to load and give truck drives of days.
MAX_KM_FROM_CENTER = 20
# Ramp speed (mph) that drive times are worked out with. 0 divided by zero on the first
# drive time, and a negative speed gave negative drive times.
RAMP_SPEED_MPH = (1, 60)


def _check_point(where: str, value, center=None) -> None:
    """A [lat, lon] pair in airport.json: two numbers, on the globe, and near the airport."""
    if not _is_lat_lon(value):
        raise ConfigError(f"airport.json: {where} should be [lat, lon] like [41.98, -87.905], got {value!r}")
    lat, lon = value
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ConfigError(f"airport.json: {where} {list(value)} isn't a place on Earth "
                          f"(latitude goes to ±90, longitude to ±180); is it [lat, lon]?")
    if center is not None:
        km = haversine_m(center[0], center[1], lat, lon) / 1000
        if km > MAX_KM_FROM_CENTER:
            raise ConfigError(f"airport.json: {where} {list(value)} is {km:,.0f} km from the airport's "
                              f"center {list(center)}; check the numbers, and that it's [lat, lon], not [lon, lat]")


def validate_airfield(airport: dict) -> None:
    """Coordinates, road edges and ramp speed: the numbers drive times are worked out from.
    Mistakes here used to show up as Python's own words ("not enough values to unpack"),
    a ZeroDivisionError on the first drive time, or silently wrong drive times."""
    _check_point("center", airport.get("center"))
    center = airport["center"]
    speed = airport.get("ramp_speed_mph", 15)
    low, high = RAMP_SPEED_MPH
    if not _is_number(speed) or not low <= speed <= high:
        raise ConfigError(f"airport.json: ramp_speed_mph should be a number of mph from {low} to {high}, "
                          f"got {speed!r}")
    nodes = airport["road_nodes"]
    for node_id, node in nodes.items():
        where = f"road node {node_id}"
        if not isinstance(node, dict):
            raise ConfigError(f"airport.json: {where} should look like "
                              f'{{"name": "...", "lat": 41.98, "lon": -87.905}}, got {node!r}')
        lat, lon = node.get("lat"), node.get("lon")
        if not (_is_number(lat) and _is_number(lon)):
            raise ConfigError(f'airport.json: {where} needs "lat" and "lon" numbers, like '
                              f'"lat": 41.98, "lon": -87.905; got lat {lat!r}, lon {lon!r}')
        _check_point(where, [lat, lon], center)
    for edge in airport["road_edges"]:
        if not (isinstance(edge, (list, tuple)) and len(edge) == 2):
            raise ConfigError(f"airport.json: road edge {edge!r} should name two road nodes, "
                              f'like ["SR_SW", "SR_W"]')
        for node_id in edge:
            if node_id not in nodes:
                raise ConfigError(f"airport.json: road edge {edge[0]}-{edge[1]}: unknown road node {node_id!r}")
    for c in airport["concourses"]:
        for end in ("start", "end"):
            _check_point(f"concourse {c.get('id')}: {end}", c.get(end), center)


def validate(airport: dict, aircraft: pd.DataFrame, services: dict) -> None:
    validate_airfield(airport)
    nodes = airport["road_nodes"]
    gates_seen: set[str] = set()
    ids_seen: set[str] = set()
    for c in airport["concourses"]:
        # A copied concourse block with the old id loads fine but counts that concourse twice.
        if c["id"] in ids_seen:
            raise ConfigError(f"airport.json: concourse id {c['id']} appears twice")
        ids_seen.add(c["id"])
        if c["road_node"] not in nodes:
            raise ConfigError(f"airport.json: concourse {c['id']}: unknown road_node {c['road_node']}")
        for g in c["gates"]:
            if g in gates_seen:
                raise ConfigError(f"airport.json: gate {g} appears twice")
            gates_seen.add(g)
        for g in c.get("widebody_gates", []):
            if g not in c["gates"]:
                raise ConfigError(f"airport.json: concourse {c['id']}: widebody gate {g} isn't in its gate list")
        # A typo in a pinned gate's name used to be ignored: the pin just never showed up.
        for g, coords in c.get("gate_coords", {}).items():
            if g not in c["gates"]:
                raise ConfigError(f"airport.json: concourse {c['id']}: gate_coords has gate {g}, "
                                  f"which isn't in its gate list")
            _check_point(f"concourse {c['id']}: gate_coords for {g}", coords, airport["center"])
        for op in c["operators"]:
            for t in op["fleet"]:
                if t not in aircraft.index:
                    raise ConfigError(f"airport.json: concourse {c['id']}: aircraft type {t} not in aircraft.csv")
            has_wide = any(aircraft.loc[t, "category"] == "widebody" for t in op["fleet"])
            if has_wide and not c.get("widebody_gates"):
                raise ConfigError(f"airport.json: concourse {c['id']} has widebody types but no widebody_gates")
    for svc in SERVICES:
        depot = services[svc]["depot"]
        if depot not in nodes:
            raise ConfigError(f"services.yaml {svc}.depot {depot} isn't a road node")
    # Each job is one truck visit, so an aircraft can't need more than one truck load.
    # Hydrant-fueled types don't use a fuel truck, so their uplift can be anything.
    loads = [("fueling", aircraft[aircraft["fuel_source"] == "truck"], "fuel_uplift_gal"),
             ("catering", aircraft, "catering_units")]
    for svc, types, col in loads:
        capacity = services[svc]["capacity"]
        for ac_type, need in types[col].items():
            if need > capacity:
                raise ConfigError(
                    f"aircraft.csv: {ac_type} {col} is {need:g}, more than one "
                    f"{services[svc]['vehicle_name'].lower()} holds (services.yaml {svc}.capacity: {capacity:g})")


def load_config(config_dir: Path | str = CONFIG_DIR) -> Config:
    config_dir = Path(config_dir)
    files = {
        "airport": config_dir / "airport.json",
        "aircraft": config_dir / "aircraft.csv",
        "services": config_dir / "services.yaml",
        "roster": config_dir / "crew_roster.csv",
    }
    digest = hashlib.sha1()
    for p in files.values():
        with _reading(p.name):
            digest.update(p.read_bytes())

    with _reading("airport.json"):
        airport = json.loads(_read_text(files["airport"]))
    with _reading("aircraft.csv"):
        aircraft = load_aircraft(files["aircraft"])
    with _reading("services.yaml"):
        services = yaml.safe_load(_read_text(files["services"]))
        validate_services(services)
    with _reading("crew_roster.csv"):
        roster = load_roster(files["roster"])
    with _reading("airport.json"):
        validate(airport, aircraft, services)
        validate_roster(roster, [c["id"] for c in airport["concourses"]])
        gates = layout_gates(airport["concourses"])
        airfield = Airfield(
            nodes=airport["road_nodes"],
            edges=[tuple(e) for e in airport["road_edges"]],
            gates=gates,
            speed_m_per_min=float(airport.get("ramp_speed_mph", 15)) * MPH_TO_M_PER_MIN,
        )
    return Config(airport, aircraft, services, roster, airfield, digest.hexdigest()[:12])
