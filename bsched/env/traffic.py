"""Event-driven traffic simulation on the topological graph.

Every robot movement is simulated in time order, and a bottleneck passage is
arbitrated when a robot reaches its entrance:

* each passage stores an idle or active direction and a set of admitted robots;
* when idle, a requesting robot establishes the direction (robots requesting at
  the same instant stand at the entrance node with equal progress, so ties go to
  the lower robot index);
* robots in the same direction may follow, even while opposing robots wait;
* opposing robots wait at the entrance node;
* the direction is released when the last admitted robot leaves the passage.

Processing order at one time instant (the same as the passage-contention
adapter of the continuous execution):
  1. edge exits (by robot index); a robot that reaches its goal arrives,
     otherwise it requests its next edge at the same instant;
  2. passages without occupants are released (direction -> idle);
  3. requests (new ones and registered waiters) are arbitrated per passage.

With contention disabled every request is admitted immediately, so arrival
times equal departure + static route length / velocity.

Routes are static shortest paths on the topology.  The bottleneck edges are
all gate edges plus randomly chosen ordinary edges (13-18 in total, fixed seed).
"""

from __future__ import annotations

import bisect
import copy
import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import random as _random

from bsched.env.topology import TopologyEdge, TopologySpec, path_gate_ids


def _edge_key(src: int, dst: int) -> Tuple[int, int]:
    """Normalized undirected edge key."""
    return (min(src, dst), max(src, dst))


@dataclass(frozen=True)
class RoutePlan:
    node_path: List[int]
    edge_path: List[TopologyEdge]
    static_cost: float
    predicted_cost: float
    gate_ids: List[str]


@dataclass(frozen=True)
class GateSimulatorConfig:
    velocity: float = 1.0
    enable_gate_queue: bool = True       # False: contention-free setting
    n_bottleneck_min: int = 13
    n_bottleneck_max: int = 18


class TopologyRouter:
    """Static shortest-path routing and bottleneck-edge selection."""

    def __init__(self, spec: TopologySpec, config: Optional[GateSimulatorConfig] = None,
                 bottleneck_edge_keys: Optional[Set[Tuple[int, int]]] = None,
                 seed: int = 42):
        self.spec = spec
        self.config = config or GateSimulatorConfig()
        self.adj = spec.adjacency()
        if bottleneck_edge_keys is not None:
            self.bottleneck_edges: Set[Tuple[int, int]] = set(bottleneck_edge_keys)
        else:
            self.bottleneck_edges = self._select_bottleneck_edges(seed)
        self._path_cache: Dict[Tuple[int, int], RoutePlan] = {}

    def _select_bottleneck_edges(self, seed: int) -> Set[Tuple[int, int]]:
        """Select 13-18 edges as bottleneck: all gate edges + random normal edges."""
        rng = _random.Random(seed)
        gate_edge_keys = set()
        normal_edge_keys = []
        for edge in self.spec.edges:
            ek = _edge_key(edge.src, edge.dst)
            if edge.gate_id:
                gate_edge_keys.add(ek)
            else:
                if ek not in gate_edge_keys:
                    normal_edge_keys.append(ek)
        normal_edge_keys = list(set(normal_edge_keys) - gate_edge_keys)

        n_target = rng.randint(self.config.n_bottleneck_min, self.config.n_bottleneck_max)
        n_extra = max(0, n_target - len(gate_edge_keys))
        n_extra = min(n_extra, len(normal_edge_keys))
        extra = rng.sample(normal_edge_keys, n_extra) if n_extra > 0 else []
        return gate_edge_keys | set(extra)

    def shortest_path(self, start_node: int, goal_node: int) -> RoutePlan:
        """Static shortest path (edge cost = length / velocity), cached."""
        key = (int(start_node), int(goal_node))
        if key in self._path_cache:
            return self._path_cache[key]
        velocity = max(self.config.velocity, 1e-6)
        distances: Dict[int, float] = {start_node: 0.0}
        prev: Dict[int, Tuple[int, TopologyEdge]] = {}
        heap: List[Tuple[float, int]] = [(0.0, start_node)]
        while heap:
            cost, node = heapq.heappop(heap)
            if cost > distances.get(node, float("inf")):
                continue
            if node == goal_node:
                break
            for nxt, edge in self.adj.get(node, []):
                new_cost = cost + edge.length / velocity
                if new_cost < distances.get(nxt, float("inf")):
                    distances[nxt] = new_cost
                    prev[nxt] = (node, edge)
                    heapq.heappush(heap, (new_cost, nxt))

        if goal_node not in distances:
            raise ValueError(f"no route from {start_node} to {goal_node}")

        node_path = [goal_node]
        edge_path: List[TopologyEdge] = []
        cur = goal_node
        while cur != start_node:
            parent, edge = prev[cur]
            edge_path.append(edge)
            node_path.append(parent)
            cur = parent
        node_path.reverse()
        edge_path.reverse()
        static_cost = sum(edge.length / velocity for edge in edge_path)
        plan = RoutePlan(
            node_path=node_path,
            edge_path=edge_path,
            static_cost=static_cost,
            predicted_cost=distances[goal_node],
            gate_ids=path_gate_ids(edge_path),
        )
        self._path_cache[key] = plan
        return plan

IDLE = 0
# Events are grouped into one instant only when their times are exactly equal,
# so every robot accumulates its own times edge by edge.  Arrivals
# that differ only by floating-point noise are therefore ordered by time.
TIME_EPS = 0.0

# event kinds; lower value is processed first at the same instant
_EXIT = 0
_REQUEST = 1


@dataclass
class Leg:
    src: int
    dst: int
    length: float
    bottleneck: bool
    request: Optional[float] = None
    enter: Optional[float] = None
    exit: Optional[float] = None


@dataclass
class Trip:
    robot: int
    start_node: int
    goal_node: int
    depart_time: float
    route: RoutePlan
    legs: List[Leg]
    leg_idx: int = 0
    arrival_time: Optional[float] = None

    @property
    def done(self) -> bool:
        return self.arrival_time is not None


@dataclass
class PassageState:
    status: int = IDLE                                   # +1: low id -> high id, -1: reverse
    occupants: Set[int] = field(default_factory=set)
    waiters: Dict[int, Tuple[int, int, float]] = field(default_factory=dict)  # robot -> (dir, node, t_req)


def passage_direction(ek: Tuple[int, int], src: int) -> int:
    return +1 if int(src) == ek[0] else -1


class TrafficSimulator:
    def __init__(
        self,
        spec: TopologySpec,
        config: Optional[GateSimulatorConfig] = None,
        bottleneck_edge_keys: Optional[Set[Tuple[int, int]]] = None,
        seed: int = 42,
    ):
        self.spec = spec
        self.config = config or GateSimulatorConfig()
        self._router = TopologyRouter(spec, self.config,
                                      bottleneck_edge_keys=bottleneck_edge_keys, seed=seed)
        self.bottleneck_edges: Set[Tuple[int, int]] = set(self._router.bottleneck_edges)
        self.velocity = max(float(self.config.velocity), 1e-6)
        self.reset()

    # ------------------------------------------------------------------ #
    @property
    def enabled(self) -> bool:
        return bool(self.config.enable_gate_queue)

    def reset(self) -> None:
        self.now = 0.0
        self._seq = 0
        self._heap: List[Tuple[float, int, int, int]] = []   # (time, kind, robot, seq)
        self.trips: Dict[int, Trip] = {}                      # active (not yet arrived) trips
        self.history: List[Trip] = []                         # every trip, in dispatch order
        self.passages: Dict[Tuple[int, int], PassageState] = {
            ek: PassageState() for ek in sorted(self.bottleneck_edges)
        }
        self.wait_log: List[dict] = []                        # realized passage waits
        self._unreported_wait: Dict[int, float] = {}
        self._idle_times: Dict[Tuple[int, int], List[float]] = {}  # used by lookahead copies
        self._track_idle = False

    def route(self, start_node: int, goal_node: int) -> RoutePlan:
        return self._router.shortest_path(start_node, goal_node)

    # ------------------------------------------------------------------ #
    def _push(self, t: float, kind: int, robot: int) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (float(t), kind, int(robot), self._seq))

    def dispatch(self, robot: int, start_node: int, goal_node: int, depart_time: float) -> Trip:
        """Start a trip at ``depart_time`` (must not lie before the current time)."""
        robot = int(robot)
        if depart_time < self.now - 1e-6:
            raise ValueError(f"departure {depart_time} before simulator time {self.now}")
        self.advance_to(depart_time)
        if robot in self.trips:
            raise RuntimeError(f"robot {robot} still travelling at {depart_time}")
        route = self.route(start_node, goal_node)
        legs = [
            Leg(e.src, e.dst, float(e.length), _edge_key(e.src, e.dst) in self.bottleneck_edges)
            for e in route.edge_path
        ]
        trip = Trip(robot, int(start_node), int(goal_node), float(depart_time), route, legs)
        self.history.append(trip)
        if not legs:
            trip.arrival_time = float(depart_time)
            return trip
        self.trips[robot] = trip
        legs[0].request = float(depart_time)
        self._push(depart_time, _REQUEST, robot)
        # requests at the current instant are arbitrated now (after events
        # already processed at this instant, which stay final)
        self._process_instant(float(depart_time))
        return trip

    def advance_to(self, t: float) -> None:
        while self._heap and self._heap[0][0] <= t + TIME_EPS:
            self._process_instant(self._heap[0][0])
        if t > self.now:
            self.now = float(t)

    def run_to_completion(self) -> None:
        while self._heap:
            self._process_instant(self._heap[0][0])

    # ------------------------------------------------------------------ #
    def _process_instant(self, t: float) -> None:
        exits: List[int] = []
        requests: List[int] = []
        while self._heap and self._heap[0][0] <= t + TIME_EPS:
            _, kind, robot, _ = heapq.heappop(self._heap)
            (exits if kind == _EXIT else requests).append(robot)
        if t > self.now:
            self.now = t
        touched: Set[Tuple[int, int]] = set()

        # 1. edge exits
        for robot in sorted(exits):
            trip = self.trips[robot]
            leg = trip.legs[trip.leg_idx]
            if leg.bottleneck and self.enabled:
                ek = _edge_key(leg.src, leg.dst)
                self.passages[ek].occupants.discard(robot)
                touched.add(ek)
            trip.leg_idx += 1
            if trip.leg_idx >= len(trip.legs):
                trip.arrival_time = leg.exit
                del self.trips[robot]
            else:
                trip.legs[trip.leg_idx].request = t
                requests.append(robot)

        # 2. release passages left empty
        for ek in sorted(touched):
            st = self.passages[ek]
            if st.status != IDLE and not st.occupants:
                st.status = IDLE
                if self._track_idle:
                    self._idle_times.setdefault(ek, []).append(t)

        # 3. requests
        cands: Dict[Tuple[int, int], List[int]] = {}
        for robot in sorted(set(requests)):
            trip = self.trips[robot]
            leg = trip.legs[trip.leg_idx]
            if not (leg.bottleneck and self.enabled):
                self._admit(robot, t)
                continue
            ek = _edge_key(leg.src, leg.dst)
            cands.setdefault(ek, []).append(robot)
        for ek in sorted(touched):
            if self.passages[ek].waiters:
                cands.setdefault(ek, [])
        for ek in sorted(cands):
            self._arbitrate(ek, cands[ek], t)

    def _arbitrate(self, ek: Tuple[int, int], new_requests: List[int], t: float) -> None:
        st = self.passages[ek]
        pool: Dict[int, int] = {}
        for robot, (d, _node, _t0) in st.waiters.items():
            pool[robot] = d
        for robot in new_requests:
            leg = self.trips[robot].legs[self.trips[robot].leg_idx]
            pool[robot] = passage_direction(ek, leg.src)
        if not pool:
            return
        if st.status == IDLE:
            winner = min(pool)
            st.status = pool[winner]
        for robot in sorted(pool):
            d = pool[robot]
            if d == st.status:
                w = st.waiters.pop(robot, None)
                if w is not None:
                    wait = t - w[2]
                    self.wait_log.append({
                        "robot": robot, "passage": list(ek), "direction": d, "node": w[1],
                        "t_request": w[2], "t_admit": t, "wait": wait,
                    })
                    self._unreported_wait[robot] = self._unreported_wait.get(robot, 0.0) + wait
                st.occupants.add(robot)
                self._admit(robot, t)
            elif robot not in st.waiters:
                leg = self.trips[robot].legs[self.trips[robot].leg_idx]
                st.waiters[robot] = (d, leg.src, t)

    def _admit(self, robot: int, t: float) -> None:
        trip = self.trips[robot]
        leg = trip.legs[trip.leg_idx]
        leg.enter = t
        leg.exit = t + leg.length / self.velocity
        self._push(leg.exit, _EXIT, robot)

    # ------------------------------------------------------------------ #
    def lookahead(self) -> "Lookahead":
        """Predict the future assuming no further dispatch."""
        sim = self._clone_state()
        sim._track_idle = True
        sim._idle_times = {}
        active = {r: tr for r, tr in sim.trips.items()}
        sim.run_to_completion()
        arrivals = {r: float(tr.arrival_time) for r, tr in active.items()}
        # every future release instant per passage (ascending); valid until the
        # next dispatch, so features can be computed at any later env time
        release = {ek: list(ts) for ek, ts in sim._idle_times.items()}
        waits: Dict[int, float] = {}
        for rec in sim.wait_log[len(self.wait_log):]:
            waits[rec["robot"]] = waits.get(rec["robot"], 0.0) + rec["wait"]
        return Lookahead(arrivals=arrivals, passage_release=release, pending_waits=waits)

    def _clone_state(self) -> "TrafficSimulator":
        """Copy of the mutable traffic state; spec, router and routes are shared."""
        sim = copy.copy(self)
        sim._heap = list(self._heap)
        sim.trips = {
            r: Trip(tr.robot, tr.start_node, tr.goal_node, tr.depart_time, tr.route,
                    [copy.copy(leg) for leg in tr.legs], tr.leg_idx, tr.arrival_time)
            for r, tr in self.trips.items()
        }
        sim.history = []
        sim.passages = {
            ek: PassageState(st.status, set(st.occupants), dict(st.waiters))
            for ek, st in self.passages.items()
        }
        sim.wait_log = list(self.wait_log)
        sim._unreported_wait = dict(self._unreported_wait)
        sim._idle_times = {ek: list(ts) for ek, ts in self._idle_times.items()}
        return sim

    def pop_realized_waits(self) -> Dict[int, float]:
        out, self._unreported_wait = self._unreported_wait, {}
        return out

    def is_travelling(self, robot: int) -> bool:
        return int(robot) in self.trips

    def passage_features(self, current_time: float, release: Dict[Tuple[int, int], List[float]],
                         max_slots: int = 18) -> List[Tuple[float, float, float]]:
        """Per-passage (direction_enc, normalized time until available, valid).

        ``release`` maps a passage to its predicted release instants
        (``Lookahead.passage_release``); the time until available is measured to
        the first release after ``current_time``.  The simulator must have been
        advanced to ``current_time``.

        direction_enc: 0 idle, -1 low id -> high id, +1 high id -> low id

        """
        feats = []
        for ek in sorted(self.bottleneck_edges)[:max_slots]:
            st = self.passages[ek]
            if st.status == IDLE or not self.enabled:
                feats.append((0.0, 0.0, 1.0))
                continue
            dir_enc = -1.0 if st.status > 0 else 1.0
            times = release.get(ek, [])
            k = bisect.bisect_right(times, current_time)
            if k >= len(times):
                raise RuntimeError(f"passage {ek} busy at {current_time} without predicted release")
            wait = max(0.0, times[k] - current_time)
            feats.append((dir_enc, min(wait / 10.0, 1.0), 1.0))
        while len(feats) < max_slots:
            feats.append((0.0, 0.0, 0.0))
        return feats

    def export_log(self) -> dict:
        trips = []
        for tr in self.history:
            trips.append({
                "robot": tr.robot, "start_node": tr.start_node, "goal_node": tr.goal_node,
                "depart_time": tr.depart_time, "arrival_time": tr.arrival_time,
                "route_nodes": list(tr.route.node_path),
                "legs": [vars(leg).copy() for leg in tr.legs],
            })
        return {"trips": trips, "passage_waits": list(self.wait_log),
                "bottleneck_edges": [list(ek) for ek in sorted(self.bottleneck_edges)]}


@dataclass
class Lookahead:
    arrivals: Dict[int, float]
    passage_release: Dict[Tuple[int, int], List[float]]
    pending_waits: Dict[int, float]
