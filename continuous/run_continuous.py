"""Continuous execution of high-level schedules in VMAS with MPPI.

Open-loop replay protocol: every robot executes its exported dispatch sequence
(task legs and the final depot return) along the exported topology routes.
Coalition semantics follow the high-level model: a task starts only when all
dispatched members are at the task node and their summed capabilities cover
the requirement vector; it lasts ``delta_j * k_time`` seconds and then
releases every member, which immediately starts its next leg.  Robots that
reach their depot after the final return leave the workspace.

Routes are converted into navigation references (tokens).  Two-lane corridors
use keep-right lane references; bottleneck edges become an approach token
(towards the entrance) and a traverse token that completes when the robot
crosses the exit aperture, both exposing the passage intent to the contention
adapter.  A reference advances only when the next one is in clear line of
sight; if the current reference is occluded (e.g. after a robot was pushed
aside in a crowded plaza) a geodesic via point is inserted.

Waiting references (adapter ON): a robot blocked at a passage parks at a free
spot of the source plaza; if the plaza that precedes a blocked passage has no
free spot, the robot waits at its current plaza before entering the connecting
corridor.  The local planner is the batched MPPI controller used throughout the
project (mppi_controller.py) with the hyper-parameters of the paper; VMAS integrates the robot dynamics and robot-robot contacts,
and walls are enforced by a signed-distance projection.

    python continuous/run_continuous.py --method ours --adapter on --instances 0 1 2
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from mppi_controller import BatchMPPI
from passage_adapter import PassageAdapter

ROOT = Path(__file__).resolve().parents[1]
LAYOUT_DIR = ROOT / "data" / "layouts"
SCHED_DIR = ROOT / "results" / "continuous" / "schedules"
RESULT_DIR = ROOT / "outputs" / "continuous" / "episodes"


# MPPI hyper-parameters of the paper
MPPI_KW = dict(
    n_samples=512, horizon=30, dt=0.1, n_substeps=2, drag=0.25, mass=1.0, u_range=1.0,
    temperature=0.3, noise_beta=0.6, noise_sigma=0.8, obstacle_margin=0.10,
    near_goal_distance=0.6, collision_cost=1.0e5, critical_weight=20.0, repulsion_weight=1.5,
    goal_weight=5.0, terminal_weight=5.0, velocity_weight=2.0, control_weight=0.05,
    agent_collision_weight=20.0, max_speed=0.2,
)


@dataclass
class ExecConfig:
    v_nominal: float = 0.2            # m/s, robot maximum speed
    hl_velocity: float = 0.2          # topology units per time unit in the high-level model
    dt: float = 0.1
    world_substeps: int = 4
    collision_force: float = 75.0
    drag: float = 0.25
    adv_radius: float = 0.6           # approach / lane reference switching distance
    exit_radius: float = 0.7
    kink_radius: float = 1.0
    max_time_factor: float = 1.0      # timeout = factor * T_max(200) * k_time
    stall_window_s: float = 180.0     # no progress event in this window -> global deadlock
    long_stall_s: float = 90.0        # unexplained per-robot stall reported separately
    near_miss_margin: float = 0.10
    contact_tol: float = 0.02
    los_advance_clearance: float = 0.37   # next reference must be visible with this clearance
    los_goal_clearance: float = 0.30      # current reference occluded below this -> via point
    traj_every_s: float = 1.0
    seed: int = 0


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
class Map:
    def __init__(self, geom: dict, occ: np.ndarray, device: str):
        from scipy.ndimage import distance_transform_edt

        self.geom = geom
        self.origin = np.asarray(geom["raster"]["origin"], dtype=np.float64)
        self.res = float(geom["raster"]["resolution"])
        self.occ = occ.astype(bool)
        free = ~self.occ
        sdf = distance_transform_edt(free) * self.res - distance_transform_edt(self.occ) * self.res
        self.sdf_np = sdf.astype(np.float32)
        gy, gx = np.gradient(self.sdf_np, self.res)
        self.device = device
        self.field = torch.from_numpy(np.stack([self.sdf_np, gx, gy])).to(device)[None]  # (1,3,H,W)
        self.H, self.W = self.sdf_np.shape
        self._graph = None
        self._geo_cache = {}

    def sample(self, xy: torch.Tensor) -> torch.Tensor:
        """Bilinear (sdf, dsdf/dx, dsdf/dy) at (N, 2) points."""
        gx = (xy[:, 0] - float(self.origin[0])) / self.res
        gy = (xy[:, 1] - float(self.origin[1])) / self.res
        xn = (gx + 0.5) / self.W * 2 - 1
        yn = (gy + 0.5) / self.H * 2 - 1
        grid = torch.stack([xn, yn], dim=-1).view(1, -1, 1, 2).float()
        out = torch.nn.functional.grid_sample(self.field, grid, mode="bilinear",
                                              padding_mode="border", align_corners=False)
        return out.view(3, -1).T  # (N, 3)

    def sdf_at(self, q) -> float:
        ix = int(round((q[0] - self.origin[0]) / self.res))
        iy = int(round((q[1] - self.origin[1]) / self.res))
        if 0 <= iy < self.H and 0 <= ix < self.W:
            return float(self.sdf_np[iy, ix])
        return -1.0

    def los(self, a, b, clearance: float) -> bool:
        """Segment a-b keeps at least ``clearance`` from every wall."""
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        n = max(2, int(np.linalg.norm(b - a) / (0.5 * self.res)) + 1)
        pts = a[None] + (b - a)[None] * np.linspace(0.0, 1.0, n)[:, None]
        ix = np.rint((pts[:, 0] - self.origin[0]) / self.res).astype(int)
        iy = np.rint((pts[:, 1] - self.origin[1]) / self.res).astype(int)
        if ix.min() < 0 or iy.min() < 0 or ix.max() >= self.W or iy.max() >= self.H:
            return False
        return bool(self.sdf_np[iy, ix].min() >= clearance)

    # ---- geodesic recovery (coarse 0.1 m configuration-space grid) ----
    def _build_graph(self, clearance: float = 0.33):
        from scipy.sparse import csr_matrix

        step = 2
        sdf_c = self.sdf_np[::step, ::step]
        free = sdf_c >= clearance
        Hc, Wc = free.shape
        idx = -np.ones((Hc, Wc), dtype=np.int64)
        idx[free] = np.arange(int(free.sum()))
        rows, cols, wts = [], [], []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            y0, y1 = max(0, -dy), Hc - max(0, dy)
            x0, x1 = max(0, -dx), Wc - max(0, dx)
            src = free[y0:y1, x0:x1] & free[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            rows.append(idx[y0:y1, x0:x1][src])
            cols.append(idx[y0 + dy:y1 + dy, x0 + dx:x1 + dx][src])
            wts.append(np.full(int(src.sum()), np.hypot(dy, dx) * step * self.res))
        n = int(free.sum())
        g = csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        cy, cx = np.nonzero(free)
        self._graph = (g, idx, step, np.stack([self.origin[0] + cx * step * self.res,
                                               self.origin[1] + cy * step * self.res], axis=1))

    def _cell(self, q):
        g, idx, step, xy = self._graph
        cx = int(round((q[0] - self.origin[0]) / (step * self.res)))
        cy = int(round((q[1] - self.origin[1]) / (step * self.res)))
        best, best_d = -1, 1e9
        for r in range(0, 6):
            for yy in range(cy - r, cy + r + 1):
                for xx in range(cx - r, cx + r + 1):
                    if 0 <= yy < idx.shape[0] and 0 <= xx < idx.shape[1] and idx[yy, xx] >= 0:
                        d = (yy - cy) ** 2 + (xx - cx) ** 2
                        if d < best_d:
                            best, best_d = int(idx[yy, xx]), d
            if best >= 0:
                return best
        return -1

    def via_point(self, pos, goal, clearance: float):
        """Farthest point of the geodesic path to ``goal`` that is visible from ``pos``."""
        from scipy.sparse.csgraph import dijkstra

        if self._graph is None:
            self._build_graph()
        g, idx, step, xy = self._graph
        tgt = self._cell(goal)
        src = self._cell(pos)
        if tgt < 0 or src < 0:
            return None
        if tgt not in self._geo_cache:
            _, pred = dijkstra(g, directed=False, indices=tgt, return_predecessors=True)
            self._geo_cache[tgt] = pred
        pred = self._geo_cache[tgt]
        path = [src]
        while len(path) < 80 and path[-1] != tgt and pred[path[-1]] >= 0:
            path.append(int(pred[path[-1]]))
        if len(path) < 2:
            return None
        for k in range(len(path) - 1, 0, -1):
            if self.los(pos, xy[path[k]], clearance):
                return xy[path[k]]
        return xy[path[min(3, len(path) - 1)]]


def _seg_intersect(p1, p2, p3, p4) -> bool:
    d1 = p2 - p1
    d2 = p4 - p3
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-12:
        return False
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / cross
    u = ((p3[0] - p1[0]) * d1[1] - (p3[1] - p1[1]) * d1[0]) / cross
    return 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0


@dataclass
class Token:
    kind: str                       # 'wp' | 'approach' | 'traverse'
    targets: list                   # list of np.ndarray (traverse: [kink?, exit])
    radius: float = 0.6
    pid: str | None = None
    direction: int = 0
    aperture: tuple | None = None   # (p_left, p_right, into_plaza_normal)
    exit_node: int | None = None
    sub: int = 0
    edge: tuple = (-1, -1)          # (from, to) topology nodes
    first_of_edge: bool = False
    next_passage: tuple | None = None   # (pid, direction, plaza) of the bottleneck edge after this edge


def route_tokens(route: list[int], geom: dict, adapter: PassageAdapter, cfg: ExecConfig) -> list[Token]:
    toks: list[Token] = []
    hops = list(zip(route[:-1], route[1:]))
    for h, (a, b) in enumerate(hops):
        key = f"{min(a, b)}_{max(a, b)}"
        e = geom["edges"][key]
        nxt = None
        if h + 1 < len(hops):
            c = hops[h + 1][1]
            e2 = geom["edges"][f"{min(b, c)}_{max(b, c)}"]
            if e2["bottleneck"]:
                pid2 = adapter.edge_to_pid[(b, c)]
                nxt = (pid2, adapter.direction(adapter.passages[pid2]["edge"], b), b)
        start = len(toks)
        if e["bottleneck"]:
            line = [np.asarray(q) for q in e["center_line"]]
            if e["edge"][0] != a:
                line = line[::-1]
            mouth_a = np.asarray(e["mouth"][str(a)])
            t_a = np.asarray(e["mouth_dir"][str(a)])
            mouth_b = np.asarray(e["mouth"][str(b)])
            t_b = np.asarray(e["mouth_dir"][str(b)])
            pid = adapter.edge_to_pid[(a, b)]
            ps = adapter.passages[pid]
            d = adapter.direction(ps["edge"], a)
            end_b = geom["passages"][pid]["ends"][str(b)]
            ap = (np.asarray(end_b["aperture"][0]), np.asarray(end_b["aperture"][1]), -t_b)
            toks.append(Token("approach", [mouth_a - 0.5 * t_a], cfg.adv_radius, pid, d, edge=(a, b)))
            toks.append(Token("traverse", list(line[1:-1]) + [mouth_b - 0.6 * t_b], cfg.exit_radius, pid, d, ap, b,
                              edge=(a, b)))
        else:
            lane = [np.asarray(q) for q in e["lanes"][f"{a}_to_{b}"]]
            toks.append(Token("wp", [lane[0]], cfg.adv_radius, edge=(a, b)))
            for k in lane[1:-1]:
                toks.append(Token("wp", [k], cfg.kink_radius, edge=(a, b)))
            toks.append(Token("wp", [lane[-1]], cfg.exit_radius, edge=(a, b)))
        toks[start].first_of_edge = True
        toks[start].next_passage = nxt
    return toks


def _current_target(tok: Token):
    return tok.targets[min(tok.sub, len(tok.targets) - 1)]


def _next_target(tokens: list[Token], k: int):
    tok = tokens[k]
    if tok.kind == "traverse" and tok.sub < len(tok.targets) - 1:
        return tok.targets[tok.sub + 1]
    if k + 1 < len(tokens):
        return tokens[k + 1].targets[0]
    return None


# --------------------------------------------------------------------------- #
# Episode
# --------------------------------------------------------------------------- #
@dataclass
class RobotState:
    legs: list
    leg: int = -1
    tokens: list = field(default_factory=list)
    tok: int = 0
    phase: str = "idle"             # travel | at_task | gone | idle
    node: int = -1                  # current plaza when not travelling
    spot: tuple | None = None
    last_progress_t: float = 0.0
    task: int = -1
    via: np.ndarray | None = None
    via_t: float = -1e9


def run_episode(record: dict, geom: dict, occ: np.ndarray, adapter_on: bool, cfg: ExecConfig,
                device: str = "cuda:0", verbose: bool = False, keep_traj: bool = True) -> dict:
    from vmas.simulator.core import Agent, Sphere, World

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    inst = record["instance"]
    sched = record["schedule"]
    R = float(geom["params"]["robot_radius"])
    scale = float(geom["params"]["scale"])
    # one topology length unit takes 1/hl_velocity time units in the high-level
    # model and scale/v_nominal seconds physically
    k_time = scale * cfg.hl_velocity / cfg.v_nominal                  # s per high-level time unit
    t_max = cfg.max_time_factor * float(inst["max_time"]) * k_time
    n_agents = int(sum(inst["agents_per_species"]))
    n_tasks = int(inst["n_tasks"])
    wdev = "cpu"                                   # VMAS physics (15 bodies) is faster on CPU
    mp = Map(geom, occ, wdev)
    adapter = PassageAdapter(geom, n_agents, R, enabled=adapter_on)

    # ---- legs per robot (decision order) ----
    legs = {i: [] for i in range(n_agents)}
    for order, ev in enumerate(sched["events"]):
        legs[int(ev["agent"])].append({**ev, "_order": order})
    for i in legs:
        legs[i].sort(key=lambda e: (e["decision_time"], e["_order"]))
    members = {t: set(int(a) for a in sched["task_members"][str(t)]) for t in range(n_tasks)}
    species = [int(s) for s in sched["agent_species"]]
    caps = np.asarray(inst["species_capabilities"], dtype=np.float64)
    reqs = np.asarray(inst["task_requirements"], dtype=np.float64)
    # high-level feasibility: summed member capabilities cover the requirement vector
    covers = {t: bool(members[t]) and bool(np.all(caps[[species[i] for i in members[t]]].sum(0) >= reqs[t] - 1e-9))
              for t in range(n_tasks)}
    completable = {t for t in range(n_tasks) if sched["task_finished"][t]}
    exec_s = [float(x) * k_time for x in inst["task_exec_times"]]

    # ---- world ----
    world = World(batch_dim=1, device=wdev, dt=cfg.dt, substeps=cfg.world_substeps,
                  collision_force=cfg.collision_force, drag=cfg.drag)
    agents = []
    for i in range(n_agents):
        ag = Agent(name=f"robot_{i}", collide=True, shape=Sphere(radius=R), u_range=1.0, mass=1.0)
        world.add_agent(ag)
        agents.append(ag)

    # ---- parking spots (service + waiting) ----
    spots = {int(k): [np.asarray(q) for q in n["service_spots"]] for k, n in geom["nodes"].items()}
    tiers = {int(k): list(n.get("spot_tier", [0] * len(n["service_spots"]))) for k, n in geom["nodes"].items()}
    spot_owner = {}                                   # (node, idx) -> robot

    def n_free(node: int, robot: int) -> int:
        return sum(1 for j in range(len(spots.get(node, [])))
                   if spot_owner.get((node, j), robot) == robot)

    def free_spot(node: int, near: np.ndarray, robot: int):
        best, best_key = None, None
        for j, q in enumerate(spots.get(node, [])):
            if spot_owner.get((node, j), robot) != robot:
                continue
            key = (tiers[node][j], float(np.linalg.norm(q - near)))
            if best_key is None or key < best_key:
                best, best_key = (node, j), key
        return best

    def take_spot(i: int, node: int, near: np.ndarray) -> bool:
        st = robots[i]
        if st.spot is not None and st.spot[0] == node:
            return True
        release_spot(i)
        sp = free_spot(node, near, i)
        if sp is None:
            return False
        spot_owner[sp] = i
        st.spot = sp
        return True

    def release_spot(i: int):
        st = robots[i]
        if st.spot is not None and spot_owner.get(st.spot) == i:
            del spot_owner[st.spot]
        st.spot = None

    robots = [RobotState(legs=legs[i]) for i in range(n_agents)]
    depot_of = [int(x) for x in sched["agent_depot_node"]]
    init_pos = np.zeros((n_agents, 2))
    for i in range(n_agents):
        node = depot_of[i]
        c = np.asarray(geom["nodes"][str(node)]["xy"])
        if not take_spot(i, node, c):
            raise RuntimeError(f"no free start spot at depot {node}")
        robots[i].node = node
        init_pos[i] = spots[node][robots[i].spot[1]]
    for i, ag in enumerate(agents):
        ag.set_pos(torch.tensor(init_pos[i:i + 1], dtype=torch.float32, device=wdev), batch_index=None)
        ag.set_vel(torch.zeros(1, 2, device=wdev), batch_index=None)

    mppi = BatchMPPI(agent_radius=R, device=device, **MPPI_KW)
    mppi.set_costmap(mp.occ, mp.origin.astype(np.float32), mp.res)

    # ---- bookkeeping ----
    task_arrived = {t: {} for t in range(n_tasks)}      # robot -> arrival time
    task_start = [None] * n_tasks
    task_finish = [None] * n_tasks
    events_log = []
    tok_stats = {"approach": 0, "traverse": 0, "traverse_fallback": 0, "wp": 0}
    last_event_t = 0.0
    active = np.ones(n_agents, dtype=bool)
    gone_pos = lambda i: np.array([1000.0 + 6.0 * i, 1000.0])  # noqa: E731
    prehold_since = {}
    prehold_log = []                                   # (robot, pid, direction, t0, t1)
    overflow_steps = 0
    recovery_events = 0
    recovery_log = []                                  # (t, robot, pos, goal) at each recovery onset
    recovering_prev = np.zeros(n_agents, dtype=bool)

    def log(kind, **kw):
        nonlocal last_event_t
        last_event_t = t
        events_log.append({"t": round(t, 2), "kind": kind, **kw})

    def start_next_leg(i: int):
        st = robots[i]
        st.leg += 1
        if st.leg >= len(st.legs):
            st.phase = "idle"                         # no further dispatch (stays at its spot)
            return
        leg = st.legs[st.leg]
        route = [int(v) for v in leg["route_nodes"]]
        st.task = int(leg["task"])
        st.tokens = route_tokens(route, geom, adapter, cfg)
        st.tok = 0
        st.via = None
        st.last_progress_t = t
        if st.tokens:
            release_spot(i)
            st.phase = "travel"
        arrive_if_done(i)

    def arrive_if_done(i: int):
        st = robots[i]
        if st.phase == "travel" and st.tok < len(st.tokens):
            return
        leg = st.legs[st.leg]
        goal = int(leg["goal_node"])
        st.node = goal
        st.via = None
        if int(leg["task"]) < 0:                     # depot return: leave the workspace
            release_spot(i)
            st.phase = "gone"
            active[i] = False
            q = gone_pos(i)
            agents[i].set_pos(torch.tensor(q[None], dtype=torch.float32, device=wdev), batch_index=None)
            agents[i].set_vel(torch.zeros(1, 2, device=wdev), batch_index=None)
            log("returned", robot=i, node=goal)
            return
        st.phase = "at_task"
        take_spot(i, goal, pos_np[i])
        task_arrived[st.task][i] = t
        log("arrive", robot=i, task=st.task)

    # ---- metrics ----
    rr_contact_prev = np.zeros((n_agents, n_agents), dtype=bool)
    rr_near_prev = np.zeros((n_agents, n_agents), dtype=bool)
    wall_prev = np.zeros(n_agents, dtype=bool)
    rr_contacts = 0
    rr_near = 0
    wall_contacts = 0
    min_rr = 1e9
    min_wall = 1e9
    contact_steps = 0
    traj = {i: [] for i in range(n_agents)}
    dist_travelled = np.zeros(n_agents)
    stall_cur = np.zeros(n_agents)            # current unexplained stall (travelling, not held)
    stall_max = np.zeros(n_agents)
    held_time = np.zeros(n_agents)
    headon_prev = {pid: False for pid in adapter.passages}
    headon_events = 0
    headon_log = []
    headon_steps = 0
    t = 0.0
    step = 0
    pos_np = init_pos.copy()
    timing = {"mppi": 0.0, "world": 0.0, "logic": 0.0}
    termination = "timeout"
    wall_t0 = time.perf_counter()

    for i in range(n_agents):
        start_next_leg(i)

    while t < t_max:
        tl = time.perf_counter()
        pos_t = torch.stack([ag.state.pos[0] for ag in agents])
        vel_t = torch.stack([ag.state.vel[0] for ag in agents])
        pos_np = pos_t.detach().cpu().numpy().astype(np.float64)

        # ---- nominal references and passage intents ----
        goals = pos_np.copy()
        intents = {}
        prehold = {}
        for i, st in enumerate(robots):
            if not active[i]:
                continue
            if st.phase == "travel":
                tok = st.tokens[st.tok]
                goals[i] = _current_target(tok)
                if tok.kind in ("approach", "traverse"):
                    intents[i] = (tok.pid, tok.direction)
                # pre-hold: the passage after this corridor is held in the opposite
                # direction and its source plaza has no free waiting spot
                if adapter.enabled and tok.first_of_edge and tok.next_passage is not None and tok.sub == 0:
                    pid2, d2, plaza2 = tok.next_passage
                    own_occ = tok.pid is not None and i in adapter.state[tok.pid].occupants
                    if not own_occ and adapter.is_blocked(pid2, d2) and n_free(plaza2, i) == 0:
                        prehold[i] = (pid2, d2, tok.edge[0])
                        intents.pop(i, None)
            elif st.spot is not None:
                goals[i] = spots[st.spot[0]][st.spot[1]]
        adapter.update(pos_np, intents, active, t)
        held, rects = adapter.blocked_robots(intents, active)
        wait_targets = {}
        for i, st in enumerate(robots):
            if st.phase != "travel":
                continue
            if i in held:
                src, mouth = held[i][2], held[i][3]
                if not take_spot(i, src, mouth):
                    overflow_steps += 1
                wait_targets[i] = spots[st.spot[0]][st.spot[1]] if st.spot is not None else pos_np[i]
            elif i in prehold:
                a_node = prehold[i][2]
                tok = st.tokens[st.tok]
                if not take_spot(i, a_node, _current_target(tok)):
                    overflow_steps += 1
                wait_targets[i] = spots[st.spot[0]][st.spot[1]] if st.spot is not None else pos_np[i]
            elif st.spot is not None:
                release_spot(i)                           # released from waiting
            if i in wait_targets:
                goals[i] = wait_targets[i]
        for i in list(prehold_since):
            if i not in prehold:
                pid2, d2, t0 = prehold_since.pop(i)
                prehold_log.append((i, pid2, d2, t0, t))
        for i, (pid2, d2, _) in prehold.items():
            if i not in prehold_since:
                prehold_since[i] = (pid2, d2, t)

        # ---- occluded reference -> geodesic via point ----
        goals_ref = goals.copy()
        recovering = np.zeros(n_agents, dtype=bool)
        for i, st in enumerate(robots):
            if not active[i] or st.phase == "gone":
                continue
            g = goals[i]
            if np.linalg.norm(g - pos_np[i]) < 0.3 or mp.los(pos_np[i], g, cfg.los_goal_clearance):
                st.via = None
                continue
            if st.via is None or t - st.via_t > 1.0 or np.linalg.norm(st.via - pos_np[i]) < 0.4:
                v = mp.via_point(pos_np[i], g, cfg.los_goal_clearance)
                st.via = v
                st.via_t = t
            if st.via is not None:
                goals[i] = st.via
                recovering[i] = True
        for i in np.nonzero(recovering & ~recovering_prev)[0]:
            recovery_log.append((round(t, 1), int(i), np.round(pos_np[i], 2).tolist(), np.round(goals_ref[i], 2).tolist(),
                                 robots[i].phase, robots[i].tokens[robots[i].tok].kind
                                 if robots[i].phase == "travel" else None))
        recovery_events += int((recovering & ~recovering_prev).sum())
        recovering_prev = recovering

        blocked = [[{"center": r_["center"], "normal": r_["normal"], "half_length": r_["half_length"],
                     "half_width": r_["half_width"]} for r_ in rects.get(i, [])] for i in range(n_agents)]
        timing["logic"] += time.perf_counter() - tl

        # ---- MPPI ----
        tm = time.perf_counter()
        mppi.set_blocked_gates(blocked, 1, n_agents)
        goals_t = torch.tensor(goals[None], dtype=torch.float32, device=device)
        pos_g = pos_t.to(device)[None]
        vel_g = vel_t.to(device)[None]
        with torch.no_grad():
            act = mppi.compute_action(pos_g, vel_g, goals_t, other_pos=pos_g, other_vel=vel_g)[0]
        act = act.to(wdev) * torch.tensor(active, dtype=torch.float32)[:, None]
        timing["mppi"] += time.perf_counter() - tm

        # ---- physics ----
        tw = time.perf_counter()
        for i, ag in enumerate(agents):
            ag.state.force = act[i:i + 1].clone()          # holonomic force dynamics
        world.step()
        new_pos = torch.stack([ag.state.pos[0] for ag in agents])
        new_vel = torch.stack([ag.state.vel[0] for ag in agents])
        samp = mp.sample(new_pos)
        sdf = samp[:, 0]
        grad = samp[:, 1:]
        gnorm = grad.norm(dim=1, keepdim=True).clamp_min(1e-6)
        n_out = grad / gnorm
        act_mask = torch.tensor(active)
        pen = (R - sdf).clamp_min(0.0) * act_mask
        if bool((pen > 0).any()):
            corr = new_pos + (pen + 1e-3 * (pen > 0))[:, None] * n_out
            vn = (new_vel * n_out).sum(1, keepdim=True)
            corr_vel = new_vel - torch.where(vn < 0, vn, torch.zeros_like(vn)) * n_out
            for i in torch.nonzero(pen > 0).flatten().tolist():
                agents[i].set_pos(corr[i:i + 1], batch_index=None)
                agents[i].set_vel(corr_vel[i:i + 1], batch_index=None)
        timing["world"] += time.perf_counter() - tw
        t += cfg.dt
        step += 1

        tl = time.perf_counter()
        prev_np = pos_np
        pos_np = torch.stack([ag.state.pos[0] for ag in agents]).detach().cpu().numpy().astype(np.float64)
        sdf_np = sdf.detach().cpu().numpy()

        # ---- safety metrics (pre-projection SDF, post-step distances) ----
        act_idx = np.nonzero(active)[0]
        if len(act_idx):
            dmat = np.linalg.norm(pos_np[:, None, :] - pos_np[None, :, :], axis=-1)
            mask = np.zeros_like(dmat, dtype=bool)
            mask[np.ix_(act_idx, act_idx)] = True
            np.fill_diagonal(mask, False)
            contact = mask & (dmat < 2 * R - cfg.contact_tol)
            near = mask & (dmat < 2 * R + cfg.near_miss_margin)
            rr_contacts += int(np.triu(contact & ~rr_contact_prev).sum())
            rr_near += int(np.triu(near & ~rr_near_prev).sum())
            contact_steps += int(contact.any())
            rr_contact_prev, rr_near_prev = contact, near
            if mask.any():
                min_rr = min(min_rr, float(dmat[mask].min()))
            w = active & (sdf_np < R - cfg.contact_tol)
            wall_contacts += int((w & ~wall_prev).sum())
            wall_prev = w
            min_wall = min(min_wall, float(sdf_np[active].min()))
            dist_travelled[active] += np.linalg.norm(pos_np[active] - prev_np[active], axis=1)

        # ---- reference progress (advance only with clear line of sight to the next one) ----
        for i, st in enumerate(robots):
            if not active[i] or st.phase != "travel":
                continue
            tok = st.tokens[st.tok]
            nxt = _next_target(st.tokens, st.tok)

            def reached(target, radius):
                d = float(np.linalg.norm(pos_np[i] - target))
                passed = False
                if nxt is not None:
                    dirv = nxt - target
                    nd = float(np.linalg.norm(dirv))
                    passed = nd > 1e-6 and d < 1.5 and float(np.dot(pos_np[i] - target, dirv)) > 0.0
                if not (d < radius or passed):
                    return False
                return d < 0.25 or nxt is None or mp.los(pos_np[i], nxt, cfg.los_advance_clearance)

            done = False
            if tok.kind == "traverse":
                if tok.sub < len(tok.targets) - 1 and reached(tok.targets[tok.sub], cfg.kink_radius):
                    tok.sub += 1
                    st.last_progress_t = t
                p_l, p_r, n_in = tok.aperture
                if _seg_intersect(prev_np[i], pos_np[i], p_l, p_r) and \
                        np.dot(pos_np[i] - prev_np[i], n_in) > 0:
                    done = True
                    tok_stats["traverse"] += 1
                else:
                    c = np.asarray(geom["nodes"][str(tok.exit_node)]["xy"])
                    rad = geom["nodes"][str(tok.exit_node)]["radius"]
                    mid_ap = 0.5 * (p_l + p_r)
                    if np.linalg.norm(pos_np[i] - c) < rad - 0.3 and np.dot(pos_np[i] - mid_ap, n_in) > 0.3:
                        done = True
                        tok_stats["traverse_fallback"] += 1
            elif i not in wait_targets and reached(tok.targets[0], tok.radius):
                done = True
                tok_stats[tok.kind] += 1
            if done:
                st.tok += 1
                st.last_progress_t = t
                st.via = None
                last_event_t = t
                if st.tok >= len(st.tokens):
                    arrive_if_done(i)

        # ---- stalls and head-on encounters ----
        for i, st in enumerate(robots):
            is_held = i in wait_targets
            if is_held:
                held_time[i] += cfg.dt
            # unexplained stall: travelling, not held by the adapter, no reference progress
            if active[i] and st.phase == "travel" and not is_held:
                stall_cur[i] += cfg.dt
            elif not is_held:
                stall_cur[i] = 0.0
            if st.phase == "travel" and st.last_progress_t >= t - 1e-9:
                stall_cur[i] = 0.0
            stall_max[i] = max(stall_max[i], stall_cur[i])
        dirs_in = {}
        for i, st in enumerate(robots):
            if not active[i] or st.phase != "travel":
                continue
            tok = st.tokens[st.tok]
            if tok.kind == "traverse" and adapter.in_passage(tok.pid, pos_np[i]):
                dirs_in.setdefault(tok.pid, set()).add(tok.direction)
        any_headon = False
        for pid in adapter.passages:
            h = len(dirs_in.get(pid, ())) == 2
            if h and not headon_prev[pid]:
                headon_events += 1
                headon_log.append([round(t, 1), None, pid])     # [start, end, passage]
            elif headon_prev[pid] and not h:
                next(e for e in reversed(headon_log) if e[2] == pid and e[1] is None)[1] = round(t, 1)
            headon_prev[pid] = h
            any_headon |= h
        headon_steps += int(any_headon)

        # ---- tasks ----
        for tsk in range(n_tasks):
            if task_finish[tsk] is not None:
                continue
            if task_start[tsk] is None:
                if covers[tsk] and members[tsk].issubset(task_arrived[tsk].keys()):
                    task_start[tsk] = t
                    log("start", task=tsk)
            elif t >= task_start[tsk] + exec_s[tsk]:
                task_finish[tsk] = t
                log("finish", task=tsk)
                for i in sorted(members[tsk]):
                    if robots[i].phase == "at_task" and robots[i].task == tsk:
                        start_next_leg(i)

        # ---- trajectory ----
        if keep_traj and step % max(1, int(round(cfg.traj_every_s / cfg.dt))) == 0:
            for i in act_idx:
                traj[int(i)].append([round(t, 1), round(float(pos_np[i, 0]), 3), round(float(pos_np[i, 1]), 3)])

        # ---- termination ----
        remaining = [tsk for tsk in completable if task_finish[tsk] is None]
        timing["logic"] += time.perf_counter() - tl
        if not remaining and not any(robots[i].phase == "travel" for i in range(n_agents) if active[i]):
            termination = "completed"
            break
        if t - last_event_t > cfg.stall_window_s:
            termination = "stall"
            break
        if verbose and step % 500 == 0:
            print(f"    t={t:7.1f}s tasks_done={sum(f is not None for f in task_finish)}/{n_tasks} "
                  f"active={int(active.sum())} rr_contacts={rr_contacts} wall={wall_contacts} "
                  f"waits={len(adapter.wait_log)} preholds={len(prehold_log)} recov={recovery_events}",
                  flush=True)

    adapter.close(t)
    for i, (pid2, d2, t0) in list(prehold_since.items()):
        prehold_log.append((i, pid2, d2, t0, t))
    long_stalls = [(i, round(float(stall_max[i]), 1)) for i in range(n_agents) if stall_max[i] >= cfg.long_stall_s]
    stuck = []
    for i, st in enumerate(robots):
        if active[i] and st.phase == "travel" and t - st.last_progress_t > cfg.long_stall_s:
            tok = st.tokens[st.tok]
            stuck.append({"robot": i, "since": round(st.last_progress_t, 1), "token": tok.kind, "pid": tok.pid,
                          "held": i in adapter.wait_since or i in prehold_since})
    wall_clock = time.perf_counter() - wall_t0

    # ---- outputs ----
    fin = [f is not None for f in task_finish]
    pred_start = [float(x) for x in sched["task_start"]]
    pred_finish = [float(x) for x in sched["task_finish"]]
    pairs = [(pred_finish[j] * k_time, task_finish[j]) for j in range(n_tasks)
             if fin[j] and sched["task_finished"][j]]
    rho = None
    if len(pairs) >= 3:
        from scipy.stats import spearmanr
        rho = float(spearmanr([a for a, _ in pairs], [b for _, b in pairs]).correlation)
    makespan = max([f for f in task_finish if f is not None], default=None)
    pred_ms = sched["last_task_finish"]
    waits = [t1 - t0 for (_, _, _, t0, t1) in adapter.wait_log] + [t1 - t0 for (_, _, _, t0, t1) in prehold_log]
    out = {
        "seed": inst["seed"],
        "adapter": "on" if adapter_on else "off",
        "k_time_s_per_unit": k_time,
        "termination": termination,
        "global_deadlock": termination == "stall",
        "sim_time_s": round(t, 2),
        "steps": step,
        "wall_clock_s": round(wall_clock, 1),
        "ms_per_step": {k: round(1000 * v / max(step, 1), 2) for k, v in timing.items()},
        "tcr": float(np.mean(fin)),
        "success": bool(all(fin)),
        "hl_tcr": float(np.mean(sched["task_finished"])),
        "makespan_s": makespan,
        "makespan_units": makespan / k_time if makespan is not None else None,
        "pred_makespan_units": pred_ms,
        "makespan_ratio": (makespan / k_time / pred_ms) if (makespan and pred_ms) else None,
        "finish_time_spearman": rho,
        "finish_time_mape": float(np.mean([abs(b - a) / max(a, 1e-6) for a, b in pairs])) if pairs else None,
        "task_start_s": task_start,
        "task_finish_s": task_finish,
        "pred_task_start_units": pred_start,
        "pred_task_finish_units": pred_finish,
        "safety": {
            "robot_robot_contacts": rr_contacts,
            "near_misses": rr_near,
            "wall_contacts": wall_contacts,
            "min_robot_distance_m": min_rr,
            "min_wall_clearance_m": min_wall,
            "contact_step_fraction": contact_steps / max(step, 1),
        },
        "stall_max_s": float(stall_max.max()),
        "long_stall_robots": long_stalls,
        "stuck_robots": stuck,
        "headon_encounters": headon_events,
        "headon_log": headon_log,
        "headon_time_s": headon_steps * cfg.dt,
        "held_time_s": float(held_time.sum()),
        "wait_max_s": float(max(waits)) if waits else 0.0,
        "wait_p95_s": float(np.percentile(waits, 95)) if waits else 0.0,
        "wait_events": len(waits),
        "prehold_events": len(prehold_log),
        "parking_overflow_steps": overflow_steps,
        "recovery_events": recovery_events,
        "recovery_log": recovery_log,
        "tokens": tok_stats,
        "adapter_stats": adapter.summary(),
        "adapter_log": adapter.log,
        "adapter_waits": adapter.wait_log,
        "prehold_waits": prehold_log,
        "distance_travelled_m": float(dist_travelled.sum()),
        "events": events_log,
    }
    if keep_traj:
        out["trajectories"] = {str(k): v for k, v in traj.items()}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", default="ours", choices=["ours", "attention_rl", "greedy", "avnr"])
    parser.add_argument("--setting", default="50_5x3")
    parser.add_argument("--adapter", choices=["on", "off"], default="on")
    parser.add_argument("--instances", type=int, nargs="*", default=None, help="indices into the schedule file")
    parser.add_argument("--schedule-dir", type=Path, default=SCHED_DIR)
    parser.add_argument("--layout-dir", type=Path, default=LAYOUT_DIR)
    parser.add_argument("--layout", default="cross_ng{ng}_s12_r3.0", help="layout name, {ng} = gates per wall")
    parser.add_argument("--out-dir", type=Path, default=RESULT_DIR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    data = json.loads((args.schedule_dir / f"{args.setting}_{args.method}.json").read_text())
    layouts = {}
    for ng in (1, 2):
        g = json.loads((args.layout_dir / f"{args.layout.format(ng=ng)}.json").read_text())
        layouts[4 * ng] = (g, np.load(args.layout_dir / g["raster"]["file"]))
    idxs = args.instances if args.instances else list(range(len(data["instances"])))
    out_dir = args.out_dir / f"{args.setting}_{args.method}_adapter{args.adapter}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = ExecConfig()
    for k in idxs:
        rec = data["instances"][k]
        ng = len(rec["instance"]["topology_spec"]["gates"])
        geom, occ = layouts[ng]
        print(f"[{args.method} adapter={args.adapter}] instance {k} seed {rec['instance']['seed']} ng={ng // 4}",
              flush=True)
        res = run_episode(rec, geom, occ, args.adapter == "on", cfg, device=args.device, verbose=args.verbose)
        (out_dir / f"seed{rec['instance']['seed']}.json").write_text(json.dumps(res), encoding="utf-8")
        print(f"   -> {res['termination']} TCR={res['tcr']:.2f} (HL {res['hl_tcr']:.2f}) SR={res['success']} "
              f"MS={res['makespan_units']} (pred {res['pred_makespan_units']:.1f}) "
              f"ratio={res['makespan_ratio']} rr={res['safety']['robot_robot_contacts']} "
              f"wall={res['safety']['wall_contacts']} headon={res['headon_encounters']} "
              f"wall_clock={res['wall_clock_s']}s", flush=True)


if __name__ == "__main__":
    main()
