"""A mistake in a config file gives a ConfigError that names the file and the
setting, never a raw traceback (README: "Make it your airport").

Each case copies config/ to a temp folder, breaks one thing, and loads it.
"""

import json
import re
import shutil

import pandas as pd
import pytest
import yaml

from core.config import CONFIG_DIR, ConfigError, load_config


def _yaml(change):
    def edit(folder):
        path = folder / "services.yaml"
        data = yaml.safe_load(path.read_text())
        change(data)
        path.write_text(yaml.safe_dump(data))
    return edit


def _json(change):
    def edit(folder):
        path = folder / "airport.json"
        data = json.loads(path.read_text())
        change(data)
        path.write_text(json.dumps(data))
    return edit


def _csv(name, change):
    def edit(folder):
        path = folder / name
        df = pd.read_csv(path, dtype=str)
        df = change(df)
        path.write_text(df.to_csv(index=False))
    return edit


def _text(name, text):
    def edit(folder):
        (folder / name).write_text(text)
    return edit


def _cell(row, col, value):
    def change(df):
        df.loc[row, col] = value
        return df
    return change


def _concourse(cid):
    return lambda a: next(c for c in a["concourses"] if c["id"] == cid)


CASES = {
    # ---- services.yaml -------------------------------------------------
    "setting missing": (
        _yaml(lambda s: s["fueling"].pop("fleet_size")),
        "services.yaml: fueling.fleet_size is missing"),
    "number below its minimum": (
        _yaml(lambda s: s["fueling"].update(fleet_size=0)),
        "services.yaml: fueling.fleet_size must be at least 1, got 0"),
    "text where a number goes": (
        _yaml(lambda s: s["catering"].update(capacity="lots")),
        "services.yaml: catering.capacity must be a number, got 'lots'"),
    "yes/no where a number goes": (
        _yaml(lambda s: s["optimizer"].update(time_limit_s=True)),
        "services.yaml: optimizer.time_limit_s must be a number, got True"),
    "unreadable clock time": (
        _yaml(lambda s: s["day"].update(end="25h")),
        "services.yaml: day.end should be a time like HH:MM, got '25h'"),
    "whole section missing": (
        _yaml(lambda s: s.pop("optimizer")),
        "services.yaml: the optimizer section is missing"),
    "truck shift with one time": (
        _yaml(lambda s: s["catering"].update(shift=["04:30"])),
        "services.yaml: catering.shift must be [start, end]"),
    "lightning section missing": (
        _yaml(lambda s: s["simulation"].pop("lightning")),
        "services.yaml: the simulation.lightning section is missing"),
    "default delay level that doesn't exist": (
        _yaml(lambda s: s["simulation"].update(default_delay_level="awful")),
        "services.yaml: default_delay_level awful isn't one of"),
    "delay level missing a setting": (
        _yaml(lambda s: s["simulation"]["delay_levels"]["bad"].pop("p_late")),
        "services.yaml: simulation.delay_levels.bad.p_late is missing"),
    "depot that isn't a road node": (
        _yaml(lambda s: s["fueling"].update(depot="NOWHERE")),
        "services.yaml fueling.depot NOWHERE isn't a road node"),
    "empty services file": (
        _text("services.yaml", ""),
        "services.yaml is empty"),
    "broken YAML": (
        _text("services.yaml", "fueling: [\n"),
        "services.yaml: "),
    # ---- airport.json --------------------------------------------------
    "gate listed twice": (
        _json(lambda a: _concourse("B")(a)["gates"].append("C3")),
        "airport.json: gate C3 appears twice"),
    "widebody gate not in the gate list": (
        _json(lambda a: _concourse("C")(a)["widebody_gates"].append("C99")),
        "airport.json: concourse C: widebody gate C99 isn't in its gate list"),
    "aircraft type not in aircraft.csv": (
        _json(lambda a: _concourse("B")(a)["operators"][0]["fleet"].update(ZZZZ=0.1)),
        "airport.json: concourse B: aircraft type ZZZZ not in aircraft.csv"),
    "unknown road node": (
        _json(lambda a: _concourse("B")(a).update(road_node="NOWHERE")),
        "airport.json: concourse B: unknown road_node NOWHERE"),
    "widebody fleet without widebody gates": (
        _json(lambda a: _concourse("B")(a)["operators"][0]["fleet"].update(B77W=0.1)),
        "airport.json: concourse B has widebody types but no widebody_gates"),
    "road nodes missing": (
        _json(lambda a: a.pop("road_nodes")),
        "airport.json: missing 'road_nodes'"),
    "broken JSON": (
        _text("airport.json", '{"code": "ORD",'),
        "airport.json: "),
    # ---- aircraft.csv --------------------------------------------------
    "aircraft column missing": (
        _csv("aircraft.csv", lambda df: df.drop(columns="ramp_crew")),
        "aircraft.csv is missing columns: ['ramp_crew']"),
    "fuel source misspelled": (
        _csv("aircraft.csv", _cell(0, "fuel_source", "pipeline")),
        "aircraft.csv: fuel_source must be truck or hydrant, got {'pipeline'}"),
    "aircraft type twice": (
        _csv("aircraft.csv", lambda df: pd.concat([df, df.iloc[[0]]])),
        "aircraft.csv: duplicate aircraft types"),
    # ---- crew_roster.csv -----------------------------------------------
    "roster concourse that doesn't exist": (
        _csv("crew_roster.csv", _cell(0, "concourse", "Z")),
        "crew_roster.csv line 2: concourse Z isn't in airport.json"),
    "roster time typo": (
        _csv("crew_roster.csv", _cell(2, "end", "24:3o")),
        "crew_roster.csv line 4: shift times should look like HH:MM, got '24:3o'"),
    "negative headcount": (
        _csv("crew_roster.csv", _cell(1, "headcount", "-2")),
        "crew_roster.csv line 3: headcount must be a whole number, 0 or more"),
    "headcount in words": (
        _csv("crew_roster.csv", _cell(0, "headcount", "ten")),
        "crew_roster.csv line 2: headcount must be a whole number, 0 or more"),
    "half a person": (
        _csv("crew_roster.csv", _cell(4, "headcount", "2.5")),
        "crew_roster.csv line 6: headcount must be a whole number, 0 or more"),
    "roster column missing": (
        _csv("crew_roster.csv", lambda df: df.drop(columns="headcount")),
        "crew_roster.csv is missing columns: ['headcount']"),
    # ---- missing files -------------------------------------------------
    "roster file missing": (
        lambda folder: (folder / "crew_roster.csv").unlink(),
        "crew_roster.csv is missing from the config folder"),
    "aircraft file missing": (
        lambda folder: (folder / "aircraft.csv").unlink(),
        "aircraft.csv is missing from the config folder"),
}


@pytest.fixture
def config_copy(tmp_path):
    folder = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, folder)
    return folder


def test_the_unbroken_copy_loads(config_copy):
    assert load_config(config_copy).code == "ORD"


@pytest.mark.parametrize("name", CASES)
def test_mistake_names_the_file_and_setting(config_copy, name):
    break_it, message = CASES[name]
    break_it(config_copy)
    with pytest.raises(ConfigError, match=re.escape(message)):
        load_config(config_copy)
