"""Airfield geometry: gate positions, the service-road graph and drive times.

Trucks drive on the service-road graph between ramp nodes, then straight across
the apron from a concourse's ramp node to the gate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_000.0
MPH_TO_M_PER_MIN = 1609.344 / 60.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


@dataclass
class Airfield:
    """Road graph + gates. Location ids are gate names or road node ids."""

    nodes: dict[str, dict]                 # node id -> {name, lat, lon}
    edges: list[tuple[str, str]]
    gates: pd.DataFrame                    # gate, concourse, terminal, lat, lon, road_node, widebody
    speed_m_per_min: float
    _node_ids: list[str] = field(default_factory=list, init=False)
    _dist: np.ndarray = field(default=None, init=False, repr=False)
    _next: np.ndarray = field(default=None, init=False, repr=False)
    _gate_index: dict = field(default_factory=dict, init=False, repr=False)
    _apron: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._node_ids = list(self.nodes)
        idx = {n: i for i, n in enumerate(self._node_ids)}
        n = len(self._node_ids)
        dist = np.full((n, n), np.inf)
        nxt = np.full((n, n), -1, dtype=int)
        for i in range(n):
            dist[i, i] = 0.0
            nxt[i, i] = i
        for a, b in self.edges:
            if a not in idx or b not in idx:
                raise ValueError(f"road edge {a}-{b} uses an unknown node")
            d = haversine_m(self.nodes[a]["lat"], self.nodes[a]["lon"],
                            self.nodes[b]["lat"], self.nodes[b]["lon"])
            i, j = idx[a], idx[b]
            if d < dist[i, j]:
                dist[i, j] = dist[j, i] = d
                nxt[i, j], nxt[j, i] = j, i
        # Floyd-Warshall: the road graph is small (tens of nodes).
        for k in range(n):
            via = dist[:, k : k + 1] + dist[k : k + 1, :]
            better = via < dist
            dist = np.where(better, via, dist)
            nxt = np.where(better, np.broadcast_to(nxt[:, k : k + 1], nxt.shape), nxt)
        if np.isinf(dist).any():
            bad = [self._node_ids[i] for i in np.where(np.isinf(dist).any(axis=1))[0]]
            raise ValueError(f"road graph is not connected; check edges for: {bad}")
        self._dist, self._next = dist, nxt
        self._node_idx = idx
        self._gate_index = dict(zip(self.gates["gate"], self.gates.to_dict("records"), strict=True))
        # Each gate's road node and apron distance never change, and the dispatchers
        # ask for them on every drive time, so work them out once here.
        self._apron = {}
        for gate, g in self._gate_index.items():
            node = self.nodes[g["road_node"]]
            self._apron[gate] = (g["road_node"], haversine_m(g["lat"], g["lon"], node["lat"], node["lon"]))

    # ---- lookups -------------------------------------------------------
    def latlon(self, loc: str) -> tuple[float, float]:
        if loc in self._gate_index:
            g = self._gate_index[loc]
            return g["lat"], g["lon"]
        node = self.nodes[loc]
        return node["lat"], node["lon"]

    def _anchor(self, loc: str) -> tuple[str, float]:
        """Road node a location hangs off, and the apron distance to it (m)."""
        return self._apron.get(loc, (loc, 0.0))

    # ---- distances -----------------------------------------------------
    def distance_m(self, a: str, b: str) -> float:
        if a == b:
            return 0.0
        na, da = self._anchor(a)
        nb, db = self._anchor(b)
        if na == nb:
            # Same ramp: drive across the apron directly.
            la, oa = self.latlon(a)
            lb, ob = self.latlon(b)
            return haversine_m(la, oa, lb, ob)
        return da + float(self._dist[self._node_idx[na], self._node_idx[nb]]) + db

    def drive_min(self, a: str, b: str) -> float:
        return self.distance_m(a, b) / self.speed_m_per_min

    def matrix_min(self, locations: list[str]) -> np.ndarray:
        n = len(locations)
        out = np.zeros((n, n))
        for i, a in enumerate(locations):
            for j, b in enumerate(locations):
                if i != j:
                    out[i, j] = self.drive_min(a, b)
        return out

    def road_path(self, a: str, b: str) -> list[str]:
        """Road node ids from a's anchor to b's anchor."""
        na, _ = self._anchor(a)
        nb, _ = self._anchor(b)
        i, j = self._node_idx[na], self._node_idx[nb]
        path = [i]
        while i != j:
            i = int(self._next[i, j])
            path.append(i)
        return [self._node_ids[k] for k in path]

    def polyline(self, a: str, b: str) -> list[tuple[float, float]]:
        """Lat/lon points a truck passes through driving from a to b."""
        if a == b:
            return [self.latlon(a)]
        na, _ = self._anchor(a)
        nb, _ = self._anchor(b)
        if na == nb:
            return [self.latlon(a), self.latlon(b)]
        pts = [self.latlon(a)]
        for node in self.road_path(a, b):
            pts.append(self.latlon(node))
        pts.append(self.latlon(b))
        # Drop consecutive duplicates (depots sit on their own node).
        dedup = [pts[0]]
        for p in pts[1:]:
            if p != dedup[-1]:
                dedup.append(p)
        return dedup


def layout_gates(concourses: list[dict]) -> pd.DataFrame:
    """Spread each concourse's gates evenly along its start->end line,
    alternating sides so they don't sit on top of each other."""
    rows = []
    for c in concourses:
        gates = c["gates"]
        (lat0, lon0), (lat1, lon1) = c["start"], c["end"]
        n = len(gates)
        # unit normal (in degree space, good enough at this scale)
        dlat, dlon = lat1 - lat0, lon1 - lon0
        length = math.hypot(dlat, dlon) or 1.0
        nlat, nlon = -dlon / length, dlat / length
        offset = 0.00025
        overrides = c.get("gate_coords", {})
        for k, gate in enumerate(gates):
            if gate in overrides:
                lat, lon = overrides[gate]
            else:
                pair = k // 2
                pairs = max(1, (n + 1) // 2)
                t = (pair + 0.5) / pairs
                side = 1 if k % 2 == 0 else -1
                lat = lat0 + dlat * t + nlat * offset * side
                lon = lon0 + dlon * t + nlon * offset * side
            rows.append({
                "gate": gate,
                "concourse": c["id"],
                "terminal": c.get("terminal", ""),
                "lat": lat,
                "lon": lon,
                "road_node": c["road_node"],
                "widebody": gate in set(c.get("widebody_gates", [])),
            })
    return pd.DataFrame(rows)
