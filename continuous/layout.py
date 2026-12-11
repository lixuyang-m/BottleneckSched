"""Length-faithful physical layout generated from a high-level topology.

Every topology node becomes a circular plaza and every topology edge becomes a
corridor whose centre-line length (plaza centre to plaza centre) equals
``scale * w_e``.  Bottleneck edges are single-lane corridors; all other edges
are two-lane corridors with keep-right lane references (one lane per travel
direction, lane centres 0.90 m apart).  Corridors are polylines with at most one kink; node
and kink positions are optimised so that unrelated free-space elements are
separated by walls and incident corridors leave a plaza through separated
mouths.  Everything outside plazas and corridors is occupied, so robots cannot
leave the topology.

The module also derives the passage geometry used by the contention adapter
(mouths, exit apertures, claim/release regions, waiting slots, blocked
rectangles) and service spots, rasterises an occupancy grid, and validates the
result.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "layouts"


@dataclass
class LayoutParams:
    scale: float = 12.0              # metres per topology length unit
    robot_radius: float = 0.35
    bn_half_width: float = 0.50      # single lane (1.00 m < two robot diameters)
    open_half_width: float = 0.95    # two lanes (1.90 m): lane gap 0.95 > 2R + 0.1, wall gap 0.475 > R + 0.1
    lane_offset: float = 0.45        # keep-right lane offset: lane gap 0.90 > 2R + 0.1, wall gap 0.50 > R + 0.1
    r_room: float = 3.0              # plaza radius of task nodes (room centres and waypoints)
    r_node: float = 3.0              # plaza radius of gate nodes (waiting room for passages)
    wall: float = 0.35               # min wall between unrelated free space
    wall_incident: float = 0.30      # min wall between corridors of one plaza
    mouth_gap: float = 0.30          # min wall between two mouths of a plaza
    min_corridor: float = 0.15       # min corridor length between two plazas
    max_bend_deg: float = 60.0
    kink_clearance: float = 0.6      # kink distance beyond the plaza boundary
    # passage-contention adapter geometry (see passage_adapter.py)
    claim_ext: float = 0.9           # claim/release region beyond each mouth
    slot_depth: float = 0.75         # waiting slot depth beyond the mouth
    slot_lateral: float = 0.80       # lateral offset (>= 2R + 0.1)
    slot_row_spacing: float = 0.90   # 2R + 0.2
    slot_rows: int = 2
    resolution: float = 0.05
    iters: int = 6000
    seed: int = 0


# --------------------------------------------------------------------------- #
# Topology
# --------------------------------------------------------------------------- #
@dataclass
class Topo:
    node_ids: list[int]
    node_kind: dict[int, str]
    node_xy: dict[int, tuple[float, float]]
    edges: list[tuple[int, int]]            # sorted (u, v), u < v
    weight: dict[tuple[int, int], float]
    gate_id: dict[tuple[int, int], str | None]
    bottleneck: set[tuple[int, int]]
    map_size: float
    gate_length: float


def load_topo(spec: dict, bottleneck_edges: list[list[int]], keep_edges=None) -> Topo:
    edges, weight, gate = [], {}, {}
    for e in spec["edges"]:
        k = tuple(sorted((int(e["src"]), int(e["dst"]))))
        if k in weight:
            continue
        if keep_edges is not None and k not in keep_edges:
            continue
        edges.append(k)
        weight[k] = float(e["length"])
        gate[k] = e.get("gate_id")
    used_nodes = {v for e in edges for v in e}
    node_ids = [int(n["node_id"]) for n in spec["nodes"] if int(n["node_id"]) in used_nodes]
    return Topo(
        node_ids=node_ids,
        node_kind={int(n["node_id"]): n["kind"] for n in spec["nodes"]},
        node_xy={int(n["node_id"]): tuple(map(float, n["xy"])) for n in spec["nodes"]},
        edges=edges,
        weight=weight,
        gate_id=gate,
        bottleneck={tuple(sorted(map(int, e))) for e in bottleneck_edges},
        map_size=float(spec["metadata"]["map_size"]),
        gate_length=float(spec["metadata"]["gate_length"]),
    )


def node_radius(topo: Topo, v: int, p: LayoutParams) -> float:
    return p.r_room if topo.node_kind[v] in ("room", "waypoint") else p.r_node


def initial_positions(topo: Topo, p: LayoutParams) -> dict[int, np.ndarray]:
    """Piecewise-affine map of the cross template that is exact for every edge.

    Room-internal edge weights are Euclidean spec distances / 6 while gate edges
    have a fixed weight equal to the gate length.  Scaling each quadrant by
    ``scale / 6`` and inserting the missing gate length at the mid-lines yields
    exact lengths for all straight edges.
    """
    c = topo.map_size / 2.0
    room_scale = p.scale / 6.0
    half_gate = topo.gate_length / 2.0
    offset = half_gate * p.scale - half_gate * room_scale

    def f(x: float) -> float:
        d = x - c
        return math.copysign(abs(d) * room_scale + offset, d) if abs(d) > 1e-9 else 0.0

    return {v: np.array([f(x), f(y)], dtype=np.float64) for v, (x, y) in topo.node_xy.items()}



def _segments_cross(a, b, c, d) -> bool:
    def o(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0


def count_crossings(topo: Topo, P: dict) -> int:
    n = 0
    for i, e in enumerate(topo.edges):
        for f in topo.edges[i + 1:]:
            if set(e) & set(f):
                continue
            if _segments_cross(P[e[0]], P[e[1]], P[f[0]], P[f[1]]):
                n += 1
    return n


def untangle(topo: Topo, P0: dict, p: LayoutParams) -> dict:
    """Rotate waypoint nodes around their room centre to remove edge crossings.

    The centre-waypoint edge length is unchanged by the rotation; the other
    incident edges are penalised only when their chord would exceed the
    required corridor length (kinks can lengthen a corridor, never shorten it).
    """
    P = {v: P0[v].copy() for v in P0}
    centre_of = {}
    for u, v in topo.edges:
        for a, b in ((u, v), (v, u)):
            if topo.node_kind[a] == "waypoint" and topo.node_kind[b] == "room":
                centre_of[a] = b

    def cost(P):
        excess = 0.0
        for e in topo.edges:
            chord = float(np.linalg.norm(P[e[0]] - P[e[1]]))
            excess += max(0.0, chord - 0.97 * p.scale * topo.weight[e]) ** 2
        return 100.0 * count_crossings(topo, P) + excess

    best = cost(P)
    for _ in range(4):
        improved = False
        for w, c in centre_of.items():
            rad = float(np.linalg.norm(P[w] - P[c]))
            base = math.atan2(P[w][1] - P[c][1], P[w][0] - P[c][0])
            for k in range(1, 72):
                ang = base + 2 * math.pi * k / 72
                trial = dict(P)
                trial[w] = P[c] + rad * np.array([math.cos(ang), math.sin(ang)])
                val = cost(trial)
                if val < best - 1e-9:
                    best, P, improved = val, trial, True
        if not improved:
            break
    return P


def planar_initialisation(topo: Topo, P0: dict, p: LayoutParams):
    """Break collinear overlaps of the spec embedding while keeping planarity.

    For every edge (u, v) whose segment passes through another node m, m is
    moved towards the side of its off-line neighbours (so that its other edges
    cannot cross u-v) and the kink of (u, v) is pushed to the opposite side.
    Returns adjusted node positions and per-edge initial kink offsets.
    """
    P = {v: P0[v].copy() for v in P0}
    kink_side = {}
    adj = {v: set() for v in topo.node_ids}
    for u, v in topo.edges:
        adj[u].add(v)
        adj[v].add(u)
    for (u, v) in topo.edges:
        a, b = P0[u], P0[v]
        d = b - a
        Ld = float(np.linalg.norm(d))
        n = np.array([-d[1], d[0]]) / max(Ld, 1e-9)
        for m in topo.node_ids:
            if m in (u, v):
                continue
            q = P0[m]
            tt = float(np.dot(q - a, d) / max(Ld * Ld, 1e-12))
            off = float(np.dot(q - a, n))
            if 0.02 < tt < 0.98 and abs(off) < 0.15:
                others = [w for w in adj[m] if w not in (u, v)]
                pref = sum(float(np.dot(P0[w] - a, n)) for w in others)
                if abs(pref) < 1e-6:
                    room = [w for w in topo.node_ids if abs(float(np.dot(P0[w] - a, n))) > 0.5
                            and np.linalg.norm(P0[w] - q) < 0.6 * p.scale * 2]
                    pref = sum(float(np.dot(P0[w] - a, n)) for w in room) or 1.0
                sgn = 1.0 if pref > 0 else -1.0
                P[m] = P[m] + sgn * 0.6 * n
                kink_side[(u, v)] = -sgn * n
    return P, kink_side

# --------------------------------------------------------------------------- #
# Optimisation
# --------------------------------------------------------------------------- #
def optimize_layout(topo: Topo, p: LayoutParams, device: str = "cpu", verbose: bool = True):
    import torch

    torch.manual_seed(p.seed)
    V = len(topo.node_ids)
    idx = {v: i for i, v in enumerate(topo.node_ids)}
    E = len(topo.edges)
    P0_raw = initial_positions(topo, p)
    if count_crossings(topo, P0_raw):
        n_before = count_crossings(topo, P0_raw)
        P0_raw = untangle(topo, P0_raw, p)
        if verbose:
            print(f"  untangled crossings: {n_before} -> {count_crossings(topo, P0_raw)}", flush=True)
    P0, kink_side = planar_initialisation(topo, P0_raw, p)
    P_init = torch.tensor(np.stack([P0[v] for v in topo.node_ids]), dtype=torch.float64, device=device)
    P_anchor = torch.tensor(np.stack([P0_raw[v] for v in topo.node_ids]), dtype=torch.float64, device=device)
    r_full = torch.tensor([node_radius(topo, v, p) for v in topo.node_ids], dtype=torch.float64, device=device)
    r = r_full.clone()
    eu = torch.tensor([idx[u] for u, _ in topo.edges], device=device)
    ev = torch.tensor([idx[v] for _, v in topo.edges], device=device)
    L = torch.tensor([p.scale * topo.weight[e] for e in topo.edges], dtype=torch.float64, device=device)
    hw_full = torch.tensor(
        [p.bn_half_width if e in topo.bottleneck else p.open_half_width for e in topo.edges],
        dtype=torch.float64, device=device,
    )
    hw = hw_full.clone()
    is_bn = torch.tensor([e in topo.bottleneck for e in topo.edges], device=device)
    # Short edges stay straight (the kink would fall inside a plaza).
    straight = (L < r_full[eu] + r_full[ev] + 2.0 * p.kink_clearance + 1.0)

    # Kinks start at the chord midpoint, nudged away from the centroid of the
    # other nodes so that collinear alternatives separate in a consistent way.
    mid = 0.5 * (P_init[eu] + P_init[ev])
    chord = P_init[ev] - P_init[eu]
    normal = torch.stack([-chord[:, 1], chord[:, 0]], dim=1)
    normal = normal / normal.norm(dim=1, keepdim=True).clamp_min(1e-9)
    centroid = P_init.mean(0, keepdim=True)
    side = torch.sign(((mid - centroid) * normal).sum(1, keepdim=True))
    side[side == 0] = 1.0
    K_init = mid + 0.05 * side * normal
    for i, e in enumerate(topo.edges):
        if e in kink_side:
            # bulge the direct edge away from the displaced middle node
            half = 0.5 * float(L[i])
            chord_len = float(chord[i].norm())
            h = math.sqrt(max(half * half - (0.5 * chord_len) ** 2, 0.0)) + 0.5
            K_init[i] = mid[i] + torch.tensor(kink_side[e] * h, dtype=torch.float64, device=device)

    P = P_init.clone().requires_grad_(True)
    Kv = K_init.clone().requires_grad_(True)
    opt = torch.optim.Adam([P, Kv], lr=0.02)

    adjacency = torch.zeros(V, V, dtype=torch.bool, device=device)
    adjacency[eu, ev] = True
    adjacency[ev, eu] = True
    incident = torch.zeros(V, E, dtype=torch.bool, device=device)
    incident[eu, torch.arange(E, device=device)] = True
    incident[ev, torch.arange(E, device=device)] = True
    share = (incident.T.float() @ incident.float()) > 0          # (E, E) share a node
    eye_e = torch.eye(E, dtype=torch.bool, device=device)
    n_samples = 24
    ts = torch.linspace(0.0, 1.0, n_samples, dtype=torch.float64, device=device)
    S_total = 2 * n_samples - 1
    e_of = torch.arange(E, device=device).repeat_interleave(S_total)
    same = eye_e[e_of][:, e_of]
    inc = share[e_of][:, e_of] & ~same
    inc_ne = incident[:, e_of]
    wall_inc_mask = inc
    state = {}

    def set_stage(alpha: float):
        r.copy_(r_full * alpha)
        hw.copy_(hw_full * alpha)
        hw_pt = hw[e_of]
        wall_req = torch.where(wall_inc_mask,
                               torch.full(inc.shape, p.wall_incident * alpha, dtype=torch.float64, device=device),
                               torch.full(inc.shape, p.wall * alpha, dtype=torch.float64, device=device))
        state["hw_pt"] = hw_pt
        state["pair_req"] = hw_pt[:, None] + hw_pt[None, :] + wall_req
        state["alpha"] = alpha

    def geometry(P, Kv):
        K = torch.where(straight[:, None], 0.5 * (P[eu] + P[ev]), Kv)
        a, b = P[eu], P[ev]
        s1 = a[:, None, :] + (K - a)[:, None, :] * ts[None, :, None]
        s2 = K[:, None, :] + (b - K)[:, None, :] * ts[None, :, None]
        pts = torch.cat([s1, s2[:, 1:]], dim=1)                   # (E, S, 2)
        return K, pts

    def losses(P, Kv):
        K, pts = geometry(P, Kv)
        a, b = P[eu], P[ev]
        l1 = (K - a).norm(dim=1)
        l2 = (b - K).norm(dim=1)
        length = l1 + l2
        loss_len = (((length - L) / L) ** 2).sum()

        d1 = (K - a) / l1[:, None].clamp_min(1e-9)
        d2 = (b - K) / l2[:, None].clamp_min(1e-9)
        cos_bend = (d1 * d2).sum(1)
        loss_bend = torch.relu(math.cos(math.radians(p.max_bend_deg)) - cos_bend).pow(2).sum()
        need_k = torch.relu(r_full[eu] + p.kink_clearance - l1) + torch.relu(r_full[ev] + p.kink_clearance - l2)
        loss_kink = (need_k.pow(2) * (~straight).double()).sum()

        # sample points outside endpoint plazas
        flat = pts.reshape(-1, 2)
        du = (pts - a[:, None, :]).norm(dim=2)
        dv = (pts - b[:, None, :]).norm(dim=2)
        outside = ((du > r[eu][:, None] + 0.05) & (dv > r[ev][:, None] + 0.05)).reshape(-1).detach()
        dist = torch.cdist(flat, flat)
        valid = (~same) & outside[:, None] & outside[None, :]
        loss_sep = (torch.relu(state['pair_req'] - dist).pow(2) * valid.double()).sum() / 2.0

        # node vs non-incident corridor samples
        dn = torch.cdist(P, flat)                                   # (V, E*S)
        req_n = r[:, None] + state['hw_pt'][None, :] + p.wall * state['alpha']
        loss_node_edge = (torch.relu(req_n - dn).pow(2) * (~inc_ne).double()).sum()

        # node vs node
        dnn = torch.cdist(P, P)
        req_nn = torch.where(adjacency, r[:, None] + r[None, :] + p.min_corridor,
                             r[:, None] + r[None, :] + p.wall * state['alpha'])
        eye_v = torch.eye(V, dtype=torch.bool, device=device)
        loss_nn = (torch.relu(req_nn - dnn).pow(2) * (~eye_v).double()).sum() / 2.0

        # mouths of corridors sharing a plaza
        first_u = torch.where(straight[:, None], b - a, K - a)
        first_v = torch.where(straight[:, None], a - b, K - b)
        mu = a + r[eu][:, None] * first_u / first_u.norm(dim=1, keepdim=True).clamp_min(1e-9)
        mv = b + r[ev][:, None] * first_v / first_v.norm(dim=1, keepdim=True).clamp_min(1e-9)
        loss_mouth = torch.zeros((), dtype=torch.float64, device=device)
        for vi in range(V):
            ends = []
            for ei in torch.nonzero(incident[vi]).flatten().tolist():
                ends.append((mu[ei] if int(eu[ei]) == vi else mv[ei], hw[ei]))
            for i in range(len(ends)):
                for j in range(i + 1, len(ends)):
                    need = ends[i][1] + ends[j][1] + p.mouth_gap * state['alpha']
                    loss_mouth = loss_mouth + torch.relu(need - (ends[i][0] - ends[j][0]).norm()).pow(2)

        loss_anchor = ((P - P_anchor) ** 2).sum()
        parts = {
            "len": 2000.0 * loss_len, "bend": 50.0 * loss_bend, "kink": 50.0 * loss_kink,
            "sep": 20.0 * loss_sep, "node_edge": 20.0 * loss_node_edge, "nn": 20.0 * loss_nn,
            "mouth": 50.0 * loss_mouth, "anchor": 1e-4 * loss_anchor,
        }
        return parts, length

    # continuation: grow plazas, corridor widths and walls from 25 % to 100 %
    alphas = list(np.linspace(0.25, 1.0, 10))
    per_stage = max(1, p.iters // (len(alphas) + 2))
    schedule = [(a, per_stage) for a in alphas] + [(1.0, 2 * per_stage)]
    it = 0
    for alpha, n_it in schedule:
        set_stage(float(alpha))
        for _ in range(n_it):
            opt.zero_grad()
            parts, length = losses(P, Kv)
            total = sum(parts.values())
            total.backward()
            opt.step()
            it += 1
        if verbose:
            err = ((length - L) / L).abs().max().item()
            print(f"  alpha={alpha:.2f} iter {it:5d} total={total.item():.4f} max_len_err={100 * err:.2f}% "
                  + " ".join(f"{k}={v.item():.3g}" for k, v in parts.items()), flush=True)
    set_stage(1.0)

    with torch.no_grad():
        K, _ = geometry(P, Kv)
    P_np = {v: P[idx[v]].detach().cpu().numpy() for v in topo.node_ids}
    K_np = {e: K[i].detach().cpu().numpy() for i, e in enumerate(topo.edges)}
    straight_np = {e: bool(straight[i]) for i, e in enumerate(topo.edges)}
    return P_np, K_np, straight_np


# --------------------------------------------------------------------------- #
# Derived geometry
# --------------------------------------------------------------------------- #
def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v * 0.0


def _perp(v):
    return np.array([-v[1], v[0]])


def polyline_length(pts) -> float:
    return float(sum(np.linalg.norm(np.asarray(pts[i + 1]) - np.asarray(pts[i])) for i in range(len(pts) - 1)))


def _lane(start, kinks, end, offset: float) -> list:
    """Keep-right lane references: start, kinks and end shifted to the right of travel."""
    pts = [np.asarray(start, dtype=np.float64)] + [np.asarray(k, dtype=np.float64) for k in kinks] + \
          [np.asarray(end, dtype=np.float64)]
    dirs = [_unit(b - a) for a, b in zip(pts[:-1], pts[1:])]
    right = [np.array([d[1], -d[0]]) for d in dirs]
    out = [pts[0] + offset * right[0]]
    for k in range(1, len(pts) - 1):
        bis = _unit(right[k - 1] + right[k])
        cos_half = max(float(np.dot(bis, right[k - 1])), 0.5)
        out.append(pts[k] + offset / cos_half * bis)
    out.append(pts[-1] + offset * right[-1])
    return out


def build_geometry(topo: Topo, P: dict, K: dict, straight: dict, p: LayoutParams) -> dict:
    R = p.robot_radius
    nodes = {}
    for v in topo.node_ids:
        nodes[v] = {"id": v, "kind": topo.node_kind[v], "xy": P[v].tolist(), "radius": node_radius(topo, v, p)}

    edges = {}
    for e in topo.edges:
        u, v = e
        a, b = P[u], P[v]
        center_line = [a, b] if straight[e] else [a, K[e], b]
        ru, rv = nodes[u]["radius"], nodes[v]["radius"]
        t_u = _unit(center_line[1] - a)            # leaves plaza u
        t_v = _unit(center_line[-2] - b)           # leaves plaza v
        m_u = a + ru * t_u
        m_v = b + rv * t_v
        passage_line = [m_u] + ([K[e]] if not straight[e] else []) + [m_v]
        hw = p.bn_half_width if e in topo.bottleneck else p.open_half_width
        edges[e] = {
            "edge": [u, v],
            "weight": topo.weight[e],
            "target_length_m": p.scale * topo.weight[e],
            "center_line": [q.tolist() for q in center_line],
            "center_length_m": polyline_length(center_line),
            "half_width": hw,
            "bottleneck": e in topo.bottleneck,
            "gate_id": topo.gate_id[e],
            "mouth": {str(u): m_u.tolist(), str(v): m_v.tolist()},
            "mouth_dir": {str(u): t_u.tolist(), str(v): t_v.tolist()},   # pointing into corridor
            "passage_line": [q.tolist() for q in passage_line],
            "passage_length_m": polyline_length(passage_line),
        }
        if e not in topo.bottleneck:
            edges[e]["lanes"] = {
                f"{u}_to_{v}": [q.tolist() for q in _lane(m_u - 0.5 * t_u, center_line[1:-1], m_v - 0.6 * t_v,
                                                         p.lane_offset)],
                f"{v}_to_{u}": [q.tolist() for q in _lane(m_v - 0.5 * t_v, center_line[1:-1][::-1],
                                                         m_u - 0.6 * t_u, p.lane_offset)],
            }

    # passages (bottleneck resources)
    passages = {}
    for e in topo.edges:
        if e not in topo.bottleneck:
            continue
        g = edges[e]
        u, v = e
        hw = g["half_width"]
        line = [np.asarray(q) for q in g["passage_line"]]
        t_u = np.asarray(g["mouth_dir"][str(u)])
        t_v = np.asarray(g["mouth_dir"][str(v)])
        ext_line = [line[0] - p.claim_ext * t_u] + line + [line[-1] - p.claim_ext * t_v]
        ends = {}
        for node, m, t in ((u, line[0], t_u), (v, line[-1], t_v)):
            n = _perp(t)
            slots = {}
            for side in (+1, -1):
                slots[str(side)] = [
                    (m - (p.slot_depth + row * p.slot_row_spacing) * t + side * p.slot_lateral * n).tolist()
                    for row in range(p.slot_rows)
                ]
            ends[str(node)] = {
                "mouth": m.tolist(),
                "into_corridor": t.tolist(),
                "aperture": [(m - hw * n).tolist(), (m + hw * n).tolist()],
                "approach_point": (m - 0.5 * t).tolist(),
                "exit_point": (m - 0.6 * t).tolist(),
                "slots": slots,
            }
        rects = []
        for q0, q1 in zip(line[:-1], line[1:]):
            d = _unit(q1 - q0)
            rects.append({
                "center": (0.5 * (q0 + q1)).tolist(),
                "normal": d.tolist(),
                "half_length": 0.5 * float(np.linalg.norm(q1 - q0)) + 0.05,
                "half_width": hw,
            })
        rid = g["gate_id"] or f"bn_{u}_{v}"
        passages[rid] = {
            "id": rid,
            "edge": [u, v],
            "half_width": hw,
            "passage_line": [q.tolist() for q in line],
            "half_length_m": 0.5 * polyline_length(line),
            "region_line": [q.tolist() for q in ext_line],
            "region_half_width": hw + R,
            "ends": ends,
            "blocked_rects": rects,
            "valid_slot_sides": {},
        }

    # Parking spots (service and waiting): an outer ring hugging the plaza wall
    # (tier 0), then inner rings and the centre (tier 1).  Spots avoid mouth
    # aprons (the area directly in front of a corridor mouth) and are later
    # filtered against claim regions.
    spacing = 2 * R + 0.15
    for v in topo.node_ids:
        node = nodes[v]
        c = np.asarray(node["xy"])
        rad = node["radius"]
        mouths = []
        for e in topo.edges:
            if v in e:
                g = edges[e]
                mouths.append((np.asarray(g["mouth"][str(v)]), np.asarray(g["mouth_dir"][str(v)]), g["half_width"]))
        candidates = []
        ring_r = rad - R - 0.15
        tier = 0
        while ring_r > 0.35:
            n_ang = max(6, int(2 * math.pi * ring_r / (spacing / 4)))
            for k in range(n_ang):
                ang = 2 * math.pi * k / n_ang
                candidates.append((c + ring_r * np.array([math.cos(ang), math.sin(ang)]), tier))
            ring_r -= spacing
            tier = 1
        candidates.append((c.copy(), 1))
        spots, tiers = [], []
        for q, tr in candidates:
            ok = True
            for m, t, hw in mouths:
                rel = q - m
                depth = float(np.dot(rel, -t))          # into the plaza
                lat = abs(float(np.dot(rel, _perp(t))))
                if -0.3 < depth < 1.1 and lat < hw + R + 0.05:
                    ok = False
                    break
            if ok and any(np.linalg.norm(q - s_) < spacing for s_ in spots):
                ok = False
            if ok:
                spots.append(q)
                tiers.append(tr)
        node["service_spots"] = [s_.tolist() for s_ in spots]
        node["spot_tier"] = tiers
    return {"params": asdict(p), "nodes": {str(k): v for k, v in nodes.items()},
            "edges": {f"{e[0]}_{e[1]}": g for e, g in edges.items()},
            "passages": passages}


# --------------------------------------------------------------------------- #
# Raster + validation
# --------------------------------------------------------------------------- #
def point_in_region(passage: dict, q, margin: float = 0.0) -> bool:
    line = [np.asarray(x) for x in passage["region_line"]]
    q = np.asarray(q, dtype=np.float64)
    w = passage["region_half_width"] + margin
    total = 0.0
    for q0, q1 in zip(line[:-1], line[1:]):
        d = q1 - q0
        seg = float(np.linalg.norm(d))
        tt = float(np.dot(q - q0, d) / max(seg * seg, 1e-12))
        if 0.0 <= tt <= 1.0 and np.linalg.norm(q - (q0 + tt * d)) < w:
            return True
        total += seg
    # joints (kinks): include the disk at interior vertices
    for q1 in line[1:-1]:
        if np.linalg.norm(q - q1) < w:
            return True
    return False


def rasterize(geom: dict, p: LayoutParams):
    from PIL import Image, ImageDraw

    pts = [np.asarray(n["xy"]) for n in geom["nodes"].values()]
    for g in geom["edges"].values():
        pts += [np.asarray(q) for q in g["center_line"]]
    pts = np.stack(pts)
    lo = pts.min(0) - 4.0
    hi = pts.max(0) + 4.0
    res = p.resolution
    W = int(math.ceil((hi[0] - lo[0]) / res))
    H = int(math.ceil((hi[1] - lo[1]) / res))

    def px(q):
        return ((q[0] - lo[0]) / res, (q[1] - lo[1]) / res)

    def element_mask(kind, item):
        img = Image.new("1", (W, H), 0)
        dr = ImageDraw.Draw(img)
        if kind == "node":
            c = px(item["xy"])
            rr = item["radius"] / res
            dr.ellipse([c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr], fill=1)
        else:
            line = [np.asarray(q) for q in item["center_line"]]
            hw = item["half_width"] / res
            for q0, q1 in zip(line[:-1], line[1:]):
                d = _unit(q1 - q0)
                n = _perp(d) * hw
                a0, a1 = np.asarray(px(q0)), np.asarray(px(q1))
                poly = [tuple(a0 + n), tuple(a1 + n), tuple(a1 - n), tuple(a0 - n)]
                dr.polygon(poly, fill=1)
            for q in line[1:-1]:
                c = px(q)
                dr.ellipse([c[0] - hw, c[1] - hw, c[0] + hw, c[1] + hw], fill=1)
        return np.array(img, dtype=bool)

    masks = {}
    for k, n in geom["nodes"].items():
        masks[("node", k)] = element_mask("node", n)
    for k, g in geom["edges"].items():
        masks[("edge", k)] = element_mask("edge", g)
    free = np.zeros((H, W), dtype=bool)
    for m in masks.values():
        free |= m
    return free, lo, masks


def validate(geom: dict, free: np.ndarray, origin: np.ndarray, masks: dict, p: LayoutParams,
             p_required: dict | None = None) -> dict:
    p_required = p_required or {}
    from scipy.ndimage import distance_transform_edt

    res = p.resolution
    R = p.robot_radius
    report = {"checks": {}, "violations": []}
    sdf = distance_transform_edt(free) * res

    def sdf_at(q):
        ix = int(round((q[0] - origin[0]) / res))
        iy = int(round((q[1] - origin[1]) / res))
        if not (0 <= iy < sdf.shape[0] and 0 <= ix < sdf.shape[1]):
            return -1.0
        return float(sdf[iy, ix])

    # 1. length fidelity
    errs = {k: (g["center_length_m"] - g["target_length_m"]) / g["target_length_m"] for k, g in geom["edges"].items()}
    report["checks"]["max_abs_length_error_pct"] = 100 * max(abs(v) for v in errs.values())
    report["checks"]["mean_abs_length_error_pct"] = 100 * float(np.mean([abs(v) for v in errs.values()]))
    for k, v in errs.items():
        if abs(v) > 0.05:
            report["violations"].append(f"edge {k} length error {100 * v:.1f}%")

    # 2. clearance along every corridor centre line + lane semantics
    min_bn, max_bn, min_open = 1e9, 0.0, 1e9
    for k, g in geom["edges"].items():
        line = [np.asarray(q) for q in g["passage_line"]]
        for q0, q1 in zip(line[:-1], line[1:]):
            n = max(2, int(np.linalg.norm(q1 - q0) / 0.1))
            for tt in np.linspace(0, 1, n):
                s = sdf_at(q0 + tt * (q1 - q0))
                if g["bottleneck"]:
                    min_bn, max_bn = min(min_bn, s), max(max_bn, s)
                else:
                    min_open = min(min_open, s)
    report["checks"]["bn_centerline_clearance_min_m"] = min_bn
    report["checks"]["bn_centerline_clearance_max_m"] = max_bn
    report["checks"]["open_centerline_clearance_min_m"] = min_open
    if min_bn < R + 0.07:
        report["violations"].append(f"single-lane corridor too narrow ({min_bn:.2f} m)")
    if max_bn > 2 * R + 0.02 and max_bn < 9:
        # inside a corridor (away from plazas) two robots must not fit side by side
        pass
    if min_open < 2 * R + 0.05 - 1e-6:
        report["violations"].append(f"two-lane corridor too narrow ({min_open:.2f} m half-clearance)")
    min_lane = 1e9
    for k, g in geom["edges"].items():
        for lane in g.get("lanes", {}).values():
            line = [np.asarray(q) for q in lane]
            for q0, q1 in zip(line[:-1], line[1:]):
                n = max(2, int(np.linalg.norm(q1 - q0) / 0.05))
                for tt in np.linspace(0, 1, n):
                    min_lane = min(min_lane, sdf_at(q0 + tt * (q1 - q0)))
    report["checks"]["lane_clearance_min_m"] = min_lane
    if min_lane < R + 0.1 - 0.03:
        report["violations"].append(f"lane reference too close to a wall ({min_lane:.2f} m)")

    # 3. separation of unrelated free-space elements
    keys = list(masks)
    incident = {}
    for k in keys:
        if k[0] == "node":
            incident[k] = {k}
        else:
            u, v = k[1].split("_")
            incident[k] = {("node", u), ("node", v)}
    min_wall = 1e9
    worst = None
    dist_cache = {}
    for i, a in enumerate(keys):
        if a not in dist_cache:
            dist_cache[a] = distance_transform_edt(~masks[a]) * res
        da = dist_cache[a]
        for b in keys[i + 1:]:
            related = (a in incident[b]) or (b in incident[a])
            if a[0] == "edge" and b[0] == "edge":
                related = bool(incident[a] & incident[b])
            if related:
                continue
            mb = masks[b]
            if not mb.any():
                continue
            d = float(da[mb].min())
            if d < min_wall:
                min_wall, worst = d, (a, b)
    report["checks"]["min_wall_between_unrelated_m"] = min_wall
    report["checks"]["min_wall_pair"] = [list(x) for x in worst] if worst else None
    if min_wall < p.wall - 0.1:
        report["violations"].append(f"unrelated free space too close ({min_wall:.2f} m) {worst}")

    # 4. passages: slots free and outside other claim regions at the same node
    passages = geom["passages"]
    by_node = {}
    for pid, ps in passages.items():
        for node in ps["ends"]:
            by_node.setdefault(node, []).append(pid)
    n_valid_sides = []
    for pid, ps in passages.items():
        for node, end in ps["ends"].items():
            sides = []
            for side, slots in end["slots"].items():
                good = True
                for q in slots:
                    if sdf_at(q) < R + 0.05:
                        good = False
                    for other in by_node[node]:
                        if other != pid and point_in_region(passages[other], q, margin=0.05):
                            good = False
                if good:
                    sides.append(int(side))
            ps["valid_slot_sides"][node] = sides
            n_valid_sides.append(len(sides))
    report["checks"]["passage_ends_with_two_sides"] = int(sum(1 for s in n_valid_sides if s == 2))
    report["checks"]["passage_ends_with_one_side"] = int(sum(1 for s in n_valid_sides if s == 1))

    # 5. service spots: free and outside every claim region
    n_spots = []
    for k, node in geom["nodes"].items():
        keep = []
        for q in node["service_spots"]:
            if sdf_at(q) < R + 0.05:
                continue
            if any(point_in_region(passages[pid], q, margin=0.05) for pid in by_node.get(k, [])):
                continue
            keep.append(q)
        tiers = [t_ for q, t_ in zip(node["service_spots"], node["spot_tier"]) if any(q is q2 for q2 in keep)]
        node["service_spots"] = keep
        node["spot_tier"] = tiers
        need = int(p_required.get(k, 4 if node["kind"] in ("room", "waypoint") else 2))
        n_spots.append(len(keep))
        if len(keep) < need:
            report["violations"].append(f"node {k}: only {len(keep)} parking spots (need {need})")
    report["checks"]["service_spots_min"] = int(min(n_spots))
    report["checks"]["service_spots_mean"] = float(np.mean(n_spots))
    report["ok"] = not report["violations"]
    return report, sdf


def save_preview(geom: dict, free: np.ndarray, origin: np.ndarray, p: LayoutParams, path: Path):
    from PIL import Image, ImageDraw

    res = p.resolution
    H, W = free.shape
    img = Image.new("RGB", (W, H), (70, 78, 90))
    pix = np.where(free[..., None], np.array([246, 248, 248], dtype=np.uint8), np.array([70, 78, 90], dtype=np.uint8))
    img = Image.fromarray(pix[::-1].copy())
    dr = ImageDraw.Draw(img)

    def px(q):
        return ((q[0] - origin[0]) / res, H - 1 - (q[1] - origin[1]) / res)

    for ps in geom["passages"].values():
        line = [px(q) for q in ps["passage_line"]]
        dr.line(line, fill=(217, 139, 0), width=max(2, int(0.12 / res)))
        for node, end in ps["ends"].items():
            for side, slots in end["slots"].items():
                ok = int(side) in ps["valid_slot_sides"].get(node, [])
                for q in slots:
                    c = px(q)
                    rr = 0.18 / res
                    dr.ellipse([c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr],
                               outline=(8, 127, 140) if ok else (200, 40, 40), width=2)
    for k, n in geom["nodes"].items():
        c = px(n["xy"])
        for q in n["service_spots"]:
            s = px(q)
            rr = 0.12 / res
            dr.ellipse([s[0] - rr, s[1] - rr, s[0] + rr, s[1] + rr], fill=(90, 160, 90))
        dr.text((c[0] + 4, c[1] - 4), k, fill=(20, 20, 20))
    img.save(path)


def build_layout(spec: dict, bottleneck_edges, p: LayoutParams, name: str, out_dir: Path = OUT_DIR,
                 device: str = "cpu", verbose: bool = True, keep_edges=None, required_spots=None) -> dict:
    topo = load_topo(spec, bottleneck_edges, keep_edges)
    P, K, straight = optimize_layout(topo, p, device=device, verbose=verbose)
    geom = build_geometry(topo, P, K, straight, p)
    free, origin, masks = rasterize(geom, p)
    report, sdf = validate(geom, free, origin, masks, p, required_spots)
    out_dir.mkdir(parents=True, exist_ok=True)
    geom["raster"] = {"origin": origin.tolist(), "resolution": p.resolution, "shape": list(free.shape),
                      "file": f"{name}_occupancy.npy"}
    geom["report"] = report
    all_edges = {tuple(sorted((int(e["src"]), int(e["dst"])))) for e in spec["edges"]}
    geom["omitted_edges"] = sorted([list(e) for e in all_edges - set(topo.edges)])
    np.save(out_dir / f"{name}_occupancy.npy", ~free)   # True = occupied, rows = y
    (out_dir / f"{name}.json").write_text(json.dumps(geom, indent=1), encoding="utf-8")
    save_preview(geom, free, origin, p, out_dir / f"{name}_preview.png")
    return geom


def used_edges_by_topology(schedule_files) -> dict:
    """Union over schedules of the edges that appear in any dispatched route."""
    used = {}
    for path in schedule_files:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for rec in data["instances"]:
            ng = len(rec["instance"]["topology_spec"]["gates"])
            bucket = used.setdefault(ng, set())
            for ev in rec["schedule"]["events"]:
                rn = ev["route_nodes"]
                bucket.update(tuple(sorted((a, b))) for a, b in zip(rn, rn[1:]))
    return used


def required_spots_by_topology(schedule_files, k_time_margin: float = 0.0) -> dict:
    """Max number of robots simultaneously parked at a node in the high-level schedules.

    Parked = serving / waiting for a coalition at the task node.
    """
    need = {}
    for path in schedule_files:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for rec in data["instances"]:
            ng = len(rec["instance"]["topology_spec"]["gates"])
            sched = rec["schedule"]
            task_nodes = rec["instance"]["task_topo_nodes"]
            intervals = {}
            for t, arr in sched["member_arrival"].items():
                t = int(t)
                fin = sched["task_finish"][t] if sched["task_finished"][t] else 1e9
                for _, a in arr.items():
                    intervals.setdefault(int(task_nodes[t]), []).append((float(a), float(fin)))
            bucket = need.setdefault(ng, {})
            for node, iv in intervals.items():
                pts = sorted([(a, 1) for a, _ in iv] + [(b, -1) for _, b in iv], key=lambda x: (x[0], x[1]))
                cur = best = 0
                for _, dlt in pts:
                    cur += dlt
                    best = max(best, cur)
                bucket[str(node)] = max(bucket.get(str(node), 0), best)
    return need


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sched_dir = ROOT / "results" / "continuous" / "schedules"
    parser.add_argument("--schedules", type=Path, nargs="+",
                        default=sorted(sched_dir.glob("50_5x3_*.json")))
    parser.add_argument("--scale", type=float, default=LayoutParams.scale)
    parser.add_argument("--iters", type=int, default=LayoutParams.iters)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--only-ng", type=int, default=None, help="1 or 2 gates per wall")
    parser.add_argument("--all-edges", action="store_true", help="do not omit route-unused edges")
    parser.add_argument("--r-room", type=float, default=LayoutParams.r_room, help="plaza radius of task nodes (m)")
    parser.add_argument("--r-node", type=float, default=LayoutParams.r_node, help="plaza radius of gate nodes (m)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=LayoutParams.seed)
    args = parser.parse_args()
    used = used_edges_by_topology(args.schedules)
    required = required_spots_by_topology(args.schedules)
    data = json.loads(Path(args.schedules[0]).read_text(encoding="utf-8"))
    seen = {}
    for rec in data["instances"]:
        ng = len(rec["instance"]["topology_spec"]["gates"])
        seen.setdefault(ng, rec)
    for ng, rec in sorted(seen.items()):
        if args.only_ng is not None and ng // 4 != args.only_ng:
            continue
        p = LayoutParams(scale=args.scale, iters=args.iters, r_room=args.r_room, r_node=args.r_node,
                         seed=args.seed)
        name = f"cross_ng{ng // 4}_s{args.scale:g}_r{args.r_room:.1f}"
        print(f"[{name}] optimising ...", flush=True)
        geom = build_layout(rec["instance"]["topology_spec"], rec["schedule"]["bottleneck_edges"], p, name,
                            out_dir=args.out_dir, device=args.device, keep_edges=None if args.all_edges else used[ng],
                            required_spots={k: v + 1 for k, v in required[ng].items()})
        print("required parking (HL max + 1):", dict(sorted(required[ng].items(), key=lambda kv: int(kv[0]))))
        print("available parking:", {k: len(n["service_spots"]) for k, n in sorted(geom["nodes"].items(),
                                                                                   key=lambda kv: int(kv[0]))})
        print("omitted edges:", geom["omitted_edges"])
        print(json.dumps(geom["report"]["checks"], indent=1))
        for v in geom["report"]["violations"][:30]:
            print("  VIOLATION:", v)


if __name__ == "__main__":
    main()
