"""Random bottlenecked topologies.

The "cross" template has four rooms in a 2 x 2 arrangement; every shared wall
has one or two gates (single-lane passages), chosen at random.  Each room has a
center node and two waypoints; gate endpoints connect to the two nearest route
nodes of their room.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from bsched.env.topology import GateSpec, TopologyEdge, TopologyNode, TopologySpec

Point2 = Tuple[float, float]


@dataclass(frozen=True)
class TopologyGeneratorConfig:
    map_size: float = 36.0
    gate_width: float = 2.2
    gate_length: float = 1.4
    approach_distance: float = 2.0
    room_edge_scale: float = 1.0 / 6.0
    seed: Optional[int] = None


class _Builder:
    def __init__(self, template: str, cfg: TopologyGeneratorConfig):
        self.template = template
        self.cfg = cfg
        self.nodes: List[TopologyNode] = []
        self.edges: List[TopologyEdge] = []
        self.gates: Dict[str, GateSpec] = {}
        self.room_centers: Dict[int, Point2] = {}
        self.task_sampling_nodes: Dict[int, List[int]] = {}
        self.depot_sampling_nodes: Dict[int, List[int]] = {}

    def add_node(self, kind: str, room_id: int, xy: Point2, name: str = "") -> int:
        node_id = len(self.nodes)
        self.nodes.append(TopologyNode(node_id, kind, room_id, xy, name))
        return node_id

    def add_edge(
        self,
        src: int,
        dst: int,
        length: Optional[float] = None,
        gate_id: Optional[str] = None,
        bidirectional: bool = True,
    ) -> None:
        if length is None:
            length = _dist(self.nodes[src].xy, self.nodes[dst].xy) * self.cfg.room_edge_scale
        self.edges.append(TopologyEdge(src, dst, max(float(length), 1e-3), gate_id, bidirectional))

    def add_room(self, room_id: int, center: Point2, n_extra_waypoints: int = 0) -> int:
        self.room_centers[room_id] = center
        center_node = self.add_node("room", room_id, center, f"room_{room_id}_center")
        route_nodes = [center_node]
        for i in range(n_extra_waypoints):
            angle = 2.0 * math.pi * i / max(n_extra_waypoints, 1)
            radius = self.cfg.map_size * 0.09
            xy = (center[0] + math.cos(angle) * radius, center[1] + math.sin(angle) * radius)
            wp = self.add_node("waypoint", room_id, xy, f"room_{room_id}_wp_{i}")
            self.add_edge(center_node, wp)
            route_nodes.append(wp)
        self.task_sampling_nodes[room_id] = list(route_nodes)
        self.depot_sampling_nodes[room_id] = [center_node]
        return center_node

    def add_gate_between(
        self,
        gate_id: str,
        room_a: int,
        room_b: int,
        xy: Point2,
        axis: str,
    ) -> None:
        half = self.cfg.gate_length / 2.0
        if axis == "vertical":
            xy_a = (xy[0] - half, xy[1])
            xy_b = (xy[0] + half, xy[1])
        elif axis == "horizontal":
            xy_a = (xy[0], xy[1] - half)
            xy_b = (xy[0], xy[1] + half)
        else:
            raise ValueError(f"unknown gate axis: {axis}")

        node_a = self.add_node("gate", room_a, xy_a, f"{gate_id}_a")
        node_b = self.add_node("gate", room_b, xy_b, f"{gate_id}_b")
        self.gates[gate_id] = GateSpec(
            gate_id=gate_id,
            room_a=room_a,
            room_b=room_b,
            node_a=node_a,
            node_b=node_b,
            width=self.cfg.gate_width,
            length=self.cfg.gate_length,
            name=gate_id,
        )
        self.add_edge(node_a, node_b, length=self.cfg.gate_length, gate_id=gate_id)

        # Approach edges connect gate endpoints to all current route nodes in the same room.
        self._connect_gate_endpoint(room_a, node_a)
        self._connect_gate_endpoint(room_b, node_b)

    def _connect_gate_endpoint(self, room_id: int, gate_node: int) -> None:
        route_nodes = list(self.task_sampling_nodes.get(room_id, []))
        if not route_nodes:
            return
        # Connect to center and nearest extra waypoint if present. This gives the
        # high-level graph route alternatives without making it dense.
        nearest = sorted(route_nodes, key=lambda nid: _dist(self.nodes[nid].xy, self.nodes[gate_node].xy))[:2]
        for nid in nearest:
            self.add_edge(gate_node, nid)

    def build(self) -> TopologySpec:
        return TopologySpec(
            template=self.template,
            nodes=self.nodes,
            edges=self.edges,
            gates=self.gates,
            room_centers=self.room_centers,
            task_sampling_nodes=self.task_sampling_nodes,
            depot_sampling_nodes=self.depot_sampling_nodes,
            metadata={
                "map_size": self.cfg.map_size,
                "gate_width": self.cfg.gate_width,
                "gate_length": self.cfg.gate_length,
            },
        )


def generate_topology_spec(
    template: str = "cross",
    *,
    config: Optional[TopologyGeneratorConfig] = None,
    seed: Optional[int] = None,
) -> TopologySpec:
    """Generate a random topology (seed None draws from OS entropy)."""

    cfg = config or TopologyGeneratorConfig(seed=seed)
    rng = random.Random(seed if seed is not None else cfg.seed)
    if template != "cross":
        raise ValueError(f"unknown template: {template}")
    return _generate_cross(cfg, rng)


def _generate_cross(cfg: TopologyGeneratorConfig, rng: random.Random) -> TopologySpec:
    b = _Builder("cross", cfg)
    w = cfg.map_size
    b.add_room(1, (w * 0.25, w * 0.25), n_extra_waypoints=2)
    b.add_room(2, (w * 0.75, w * 0.25), n_extra_waypoints=2)
    b.add_room(3, (w * 0.25, w * 0.75), n_extra_waypoints=2)
    b.add_room(4, (w * 0.75, w * 0.75), n_extra_waypoints=2)
    ng = rng.randint(1, 2)  # gates per wall
    gid = 0
    for off in _local_offsets(ng, span=w * 0.14):
        b.add_gate_between(f"gate_{gid}", 1, 3, (w * 0.25 + off, w * 0.50), axis="horizontal")
        gid += 1
        b.add_gate_between(f"gate_{gid}", 2, 4, (w * 0.75 + off, w * 0.50), axis="horizontal")
        gid += 1
        b.add_gate_between(f"gate_{gid}", 1, 2, (w * 0.50, w * 0.25 + off), axis="vertical")
        gid += 1
        b.add_gate_between(f"gate_{gid}", 3, 4, (w * 0.50, w * 0.75 + off), axis="vertical")
        gid += 1
    return b.build()


def _local_offsets(n: int, span: float) -> List[float]:
    if n <= 1:
        return [0.0]
    return [-span / 2.0 + span * i / (n - 1) for i in range(n)]


def _dist(a: Point2, b: Point2) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])
