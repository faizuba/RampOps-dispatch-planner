"""Airfield geometry: distances, gate layout and road paths."""

import pytest

from core.geo import haversine_m, layout_gates


def test_haversine_known_distances():
    assert haversine_m(41.97, -87.90, 41.97, -87.90) == 0.0
    # One degree of latitude is about 111.2 km anywhere on Earth.
    assert haversine_m(41.0, -87.9, 42.0, -87.9) == pytest.approx(111_195, rel=1e-3)
    # A degree of longitude shrinks with latitude: cos(42°) ≈ 0.743.
    assert haversine_m(42.0, -88.0, 42.0, -87.0) == pytest.approx(82_633, rel=1e-3)
    assert haversine_m(41.0, -87.0, 42.0, -88.0) == haversine_m(42.0, -88.0, 41.0, -87.0)


def concourse(**extra):
    return {"id": "Z", "gates": ["Z1", "Z2", "Z3", "Z4"], "start": [41.0, -88.0], "end": [41.0, -87.99],
            "road_node": "RAMP_Z", **extra}


def test_layout_gates_spreads_pairs_along_the_line_on_both_sides():
    gates = layout_gates([concourse()]).set_index("gate")
    assert list(gates.index) == ["Z1", "Z2", "Z3", "Z4"]
    assert (gates["concourse"] == "Z").all() and (gates["road_node"] == "RAMP_Z").all()
    # The concourse runs east-west, so a pair shares a longitude and sits either side of lat 41.0.
    assert gates.loc["Z1", "lon"] == pytest.approx(gates.loc["Z2", "lon"])
    assert gates.loc["Z1", "lat"] - 41.0 == pytest.approx(41.0 - gates.loc["Z2", "lat"])
    assert abs(gates.loc["Z1", "lat"] - 41.0) == pytest.approx(0.00025)  # not on top of each other
    # Pairs sit at 1/4 and 3/4 of the way from start to end.
    assert gates.loc["Z1", "lon"] == pytest.approx(-88.0 + 0.0025)
    assert gates.loc["Z3", "lon"] == pytest.approx(-88.0 + 0.0075)


def test_layout_gates_honors_gate_coords_and_widebody_gates():
    gates = layout_gates([concourse(gate_coords={"Z3": [41.5, -87.5]}, widebody_gates=["Z4"])]).set_index("gate")
    assert (gates.loc["Z3", "lat"], gates.loc["Z3", "lon"]) == (41.5, -87.5)
    assert gates["widebody"].to_dict() == {"Z1": False, "Z2": False, "Z3": False, "Z4": True}
    assert (gates["terminal"] == "").all()  # optional in airport.json


def test_road_path_follows_road_edges(cfg):
    af = cfg.airfield
    edges = {frozenset(e) for e in af.edges}
    gate = cfg.gates.iloc[0]
    path = af.road_path("FUEL_FARM", gate["gate"])
    assert path[0] == "FUEL_FARM"
    assert path[-1] == gate["road_node"]
    assert all(frozenset(step) in edges for step in zip(path, path[1:], strict=False))
    assert af.road_path("FUEL_FARM", "FUEL_FARM") == ["FUEL_FARM"]


def test_gates_on_one_ramp_drive_straight_across(cfg):
    af = cfg.airfield
    b1, b2 = (cfg.gates.set_index("gate").loc[g] for g in ("B1", "B2"))
    assert b1["road_node"] == b2["road_node"]
    assert af.distance_m("B1", "B2") == pytest.approx(haversine_m(b1["lat"], b1["lon"], b2["lat"], b2["lon"]))
    assert af.drive_min("B1", "B2") == pytest.approx(af.distance_m("B1", "B2") / af.speed_m_per_min)
