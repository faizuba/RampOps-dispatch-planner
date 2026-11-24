import json

import pytest

from core.config import load_config
from core.timeutil import fmt_hhmm, parse_hhmm


def test_loads_ord(cfg):
    assert cfg.code == "ORD"
    assert len(cfg.gates) == sum(len(c["gates"]) for c in cfg.concourses)
    assert cfg.gates["gate"].is_unique


def test_every_aircraft_type_in_fleets_exists(cfg):
    for c in cfg.concourses:
        for op in c["operators"]:
            for t in op["fleet"]:
                assert t in cfg.aircraft.index


def test_drive_times_are_symmetric_and_positive(cfg):
    af = cfg.airfield
    depots = [cfg.services["fueling"]["depot"], cfg.services["catering"]["depot"]]
    gates = cfg.gates["gate"].tolist()[::7]
    for a in depots + gates:
        for b in depots + gates:
            if a == b:
                assert af.drive_min(a, b) == 0
            else:
                d = af.drive_min(a, b)
                assert 0 < d < 30, (a, b, d)
                assert d == pytest.approx(af.drive_min(b, a))


def test_route_polyline_ends_at_both_locations(cfg):
    af = cfg.airfield
    pts = af.polyline("FUEL_FARM", "C17")
    assert pts[0] == af.latlon("FUEL_FARM")
    assert pts[-1] == af.latlon("C17")


def test_disconnected_road_graph_is_rejected(cfg, tmp_path):
    from core.config import CONFIG_DIR
    for name in ["aircraft.csv", "services.yaml", "crew_roster.csv"]:
        (tmp_path / name).write_bytes((CONFIG_DIR / name).read_bytes())
    airport = json.loads((CONFIG_DIR / "airport.json").read_text())
    airport["road_nodes"]["ISLAND"] = {"name": "Island", "lat": 41.99, "lon": -87.95}
    (tmp_path / "airport.json").write_text(json.dumps(airport))
    with pytest.raises(ValueError, match="not connected"):
        load_config(tmp_path)


@pytest.mark.parametrize("text,minutes", [("05:30", 330), ("00:00", 0), ("24:30", 1470), ("2026-11-24T13:05", 785)])
def test_parse_hhmm(text, minutes):
    assert parse_hhmm(text) == minutes


def test_fmt_hhmm_rolls_past_midnight():
    assert fmt_hhmm(330) == "05:30"
    assert fmt_hhmm(1470) == "00:30+1"
