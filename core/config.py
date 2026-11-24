"""Load the airport, aircraft, service and roster files from config/."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from .geo import MPH_TO_M_PER_MIN, Airfield, layout_gates
from .timeutil import parse_hhmm

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"

AIRCRAFT_COLUMNS = [
    "type", "name", "category", "seats", "fuel_uplift_gal", "fuel_source",
    "catering_units", "ramp_crew", "min_turn_min", "fuel_min", "catering_min",
    "bag_unload_min", "bag_load_min",
]
ROSTER_COLUMNS = ["concourse", "shift", "start", "end", "headcount"]
SERVICES = ("fueling", "catering")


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

    def concourse(self, cid: str) -> dict:
        for c in self.concourses:
            if c["id"] == cid:
                return c
        raise KeyError(cid)

    def day_start(self) -> int:
        return parse_hhmm(self.services["day"]["start"])

    def day_end(self) -> int:
        return parse_hhmm(self.services["day"]["end"])

    def chart_range(self) -> tuple[int, int]:
        d = self.services["day"]
        return parse_hhmm(d["chart_start"]), parse_hhmm(d["chart_end"])

    def airline_name(self, code: str) -> str:
        return self.airport.get("airlines", {}).get(code, {}).get("name", code)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_aircraft(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in AIRCRAFT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    df["type"] = df["type"].astype(str).str.strip()
    df["fuel_source"] = df["fuel_source"].astype(str).str.strip().str.lower()
    bad = set(df["fuel_source"]) - {"truck", "hydrant"}
    if bad:
        raise ValueError(f"{path.name}: fuel_source must be truck or hydrant, got {bad}")
    if df["type"].duplicated().any():
        raise ValueError(f"{path.name}: duplicate aircraft types")
    return df.set_index("type", drop=False)


def load_roster(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"start": str, "end": str})
    missing = [c for c in ROSTER_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    df["concourse"] = df["concourse"].astype(str).str.strip()
    df["headcount"] = df["headcount"].astype(int)
    return df[ROSTER_COLUMNS]


def validate(airport: dict, aircraft: pd.DataFrame, services: dict) -> None:
    nodes = airport["road_nodes"]
    gates_seen: set[str] = set()
    for c in airport["concourses"]:
        if c["road_node"] not in nodes:
            raise ValueError(f"concourse {c['id']}: unknown road_node {c['road_node']}")
        for g in c["gates"]:
            if g in gates_seen:
                raise ValueError(f"gate {g} appears twice")
            gates_seen.add(g)
        for g in c.get("widebody_gates", []):
            if g not in c["gates"]:
                raise ValueError(f"concourse {c['id']}: widebody gate {g} isn't in its gate list")
        for op in c["operators"]:
            for t in op["fleet"]:
                if t not in aircraft.index:
                    raise ValueError(f"concourse {c['id']}: aircraft type {t} not in aircraft.csv")
            has_wide = any(aircraft.loc[t, "category"] == "widebody" for t in op["fleet"])
            if has_wide and not c.get("widebody_gates"):
                raise ValueError(f"concourse {c['id']} has widebody types but no widebody_gates")
    for svc in SERVICES:
        depot = services[svc]["depot"]
        if depot not in nodes:
            raise ValueError(f"services.yaml {svc}.depot {depot} isn't a road node")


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
        digest.update(p.read_bytes())

    airport = json.loads(_read_text(files["airport"]))
    aircraft = load_aircraft(files["aircraft"])
    services = yaml.safe_load(_read_text(files["services"]))
    roster = load_roster(files["roster"])
    validate(airport, aircraft, services)

    gates = layout_gates(airport["concourses"])
    airfield = Airfield(
        nodes=airport["road_nodes"],
        edges=[tuple(e) for e in airport["road_edges"]],
        gates=gates,
        speed_m_per_min=float(airport.get("ramp_speed_mph", 15)) * MPH_TO_M_PER_MIN,
    )
    return Config(airport, aircraft, services, roster, airfield, digest.hexdigest()[:12])
