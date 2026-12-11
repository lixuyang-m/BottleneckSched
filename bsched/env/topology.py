"""Topological graph of an environment.

Rooms, sparse navigation waypoints, gates (bottleneck passages between two
rooms) and weighted route edges.  The same specification is used by the
scheduler and by the continuous-navigation layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Point2 = Tuple[float, float]

NODE_ROOM = "room"
NODE_WAYPOINT = "waypoint"
NODE_GATE = "gate"


@dataclass(frozen=True)
class TopologyNode:
    """A sparse topological node used by the high-level graph."""

    node_id: int
    kind: str
    room_id: int
    xy: Point2
    name: str = ""


@dataclass(frozen=True)
class TopologyEdge:
    """A weighted route edge.

    If gate_id is set, this edge is the single-capacity resource edge crossing a
    gate.  Non-gate edges are ordinary intra-room or approach-route segments.
    """

    src: int
    dst: int
    length: float
    gate_id: Optional[str] = None
    bidirectional: bool = True


@dataclass(frozen=True)
class GateSpec:
    """A gate resource connecting two rooms via two endpoint nodes."""

    gate_id: str
    room_a: int
    room_b: int
    node_a: int
    node_b: int
    width: float
    length: float
    name: str = ""


@dataclass
class TopologySpec:
    """Topological graph with its gates and the nodes where tasks and depots are placed."""

    template: str
    nodes: List[TopologyNode]
    edges: List[TopologyEdge]
    gates: Dict[str, GateSpec]
    room_centers: Dict[int, Point2]
    task_sampling_nodes: Dict[int, List[int]] = field(default_factory=dict)
    depot_sampling_nodes: Dict[int, List[int]] = field(default_factory=dict)
    metadata: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        node_ids = [n.node_id for n in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("TopologySpec node ids must be unique")
        node_set = set(node_ids)
        for edge in self.edges:
            if edge.src not in node_set or edge.dst not in node_set:
                raise ValueError(f"edge references missing node: {edge}")
            if edge.length <= 0:
                raise ValueError(f"edge length must be positive: {edge}")
            if edge.gate_id is not None and edge.gate_id not in self.gates:
                raise ValueError(f"edge references missing gate: {edge.gate_id}")
        for gate in self.gates.values():
            if gate.node_a not in node_set or gate.node_b not in node_set:
                raise ValueError(f"gate references missing endpoint: {gate}")

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_gates(self) -> int:
        return len(self.gates)

    def node(self, node_id: int) -> TopologyNode:
        return self.nodes[node_id]

    def adjacency(self) -> Dict[int, List[Tuple[int, TopologyEdge]]]:
        adj: Dict[int, List[Tuple[int, TopologyEdge]]] = {n.node_id: [] for n in self.nodes}
        for edge in self.edges:
            adj[edge.src].append((edge.dst, edge))
            if edge.bidirectional:
                rev = TopologyEdge(
                    src=edge.dst,
                    dst=edge.src,
                    length=edge.length,
                    gate_id=edge.gate_id,
                    bidirectional=True,
                )
                adj[edge.dst].append((edge.src, rev))
        return adj

    def to_dict(self) -> dict:
        return {
            "template": self.template,
            "nodes": [n.__dict__ for n in self.nodes],
            "edges": [e.__dict__ for e in self.edges],
            "gates": {gid: g.__dict__ for gid, g in self.gates.items()},
            "room_centers": self.room_centers,
            "task_sampling_nodes": self.task_sampling_nodes,
            "depot_sampling_nodes": self.depot_sampling_nodes,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TopologySpec":
        return cls(
            template=data["template"],
            nodes=[TopologyNode(**n) for n in data["nodes"]],
            edges=[TopologyEdge(**e) for e in data["edges"]],
            gates={gid: GateSpec(**g) for gid, g in data["gates"].items()},
            room_centers={int(k): tuple(v) for k, v in data["room_centers"].items()},
            task_sampling_nodes={int(k): list(v) for k, v in data.get("task_sampling_nodes", {}).items()},
            depot_sampling_nodes={int(k): list(v) for k, v in data.get("depot_sampling_nodes", {}).items()},
            metadata=dict(data.get("metadata", {})),
        )


def path_gate_ids(path_edges: Sequence[TopologyEdge]) -> List[str]:
    """Return gate ids used by a path, preserving order and duplicates."""

    return [edge.gate_id for edge in path_edges if edge.gate_id is not None]
