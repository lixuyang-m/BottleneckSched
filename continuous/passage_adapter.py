"""Passage-contention adapter (directional admission for single-lane passages).

Rules:
  * Each passage stores an idle or active direction and a set of admitted robots.
  * When idle, the candidate with the greatest progress inside the detection
    (claim) region establishes the direction; ties go to the lower robot index.
    Same-direction robots inside the region are then admitted as followers.
  * Opposing robots keep their traverse intent but receive deterministic
    waiting references outside the entrance and a temporary passage cost.
  * The direction is released only after all admitted robots have left the
    extended detection region.

Waiting robots stand at parking spots of the source plaza (outside every claim
region and corridor mouth), so they are registered as candidates explicitly:
a registered waiter competes with progress 0, i.e. as a robot standing at the
entrance; deeper robots win, ties go to the lower index.

Passages here are corridor polylines (possibly with one kink), so the region is
the corridor tube extended by ``claim_ext`` beyond both mouths, the progress is
the arc-length coordinate along that tube, and the temporary passage cost is one
blocked rectangle per corridor segment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

IDLE = 0


def _project(line: np.ndarray, q: np.ndarray):
    """Arc-length coordinate, distance and flat-end containment of q w.r.t. a polyline."""
    best_d, best_s, best_inside = np.inf, 0.0, False
    acc = 0.0
    nseg = len(line) - 1
    for k in range(nseg):
        q0, q1 = line[k], line[k + 1]
        d = q1 - q0
        seg = float(np.hypot(d[0], d[1]))
        tt = float(np.dot(q - q0, d) / max(seg * seg, 1e-12))
        tc = min(max(tt, 0.0), 1.0)
        dist = float(np.hypot(*(q - (q0 + tc * d))))
        # beyond a segment end is still inside if that end is an interior joint
        inside = (0.0 <= tt <= 1.0) or (tt < 0.0 and k > 0) or (tt > 1.0 and k < nseg - 1)
        if dist < best_d:
            best_d, best_s, best_inside = dist, acc + tc * seg, inside
        acc += seg
    return best_s, best_d, best_inside


@dataclass
class PassageState:
    status: int = IDLE                         # +1 = forward (first node -> second), -1 = reverse
    occupants: set = field(default_factory=set)
    entered: set = field(default_factory=set)  # occupants that have been inside the region


class PassageAdapter:
    def __init__(self, geometry: dict, n_robots: int, robot_radius: float, enabled: bool = True):
        self.enabled = bool(enabled)
        self.blocked = {}                            # robot -> (pid, direction)
        self.n = int(n_robots)
        self.R = float(robot_radius)
        self.passages = {}
        self.edge_to_pid = {}
        for pid, ps in geometry["passages"].items():
            u, v = ps["edge"]
            region = np.asarray(ps["region_line"], dtype=np.float64)
            seglen = np.linalg.norm(np.diff(region, axis=0), axis=1)
            self.passages[pid] = {
                "edge": (int(u), int(v)),
                "region": region,
                "region_len": float(seglen.sum()),
                "region_hw": float(ps["region_half_width"]),
                "line": np.asarray(ps["passage_line"], dtype=np.float64),
                "hw": float(ps["half_width"]),
                "ends": ps["ends"],
                "valid_sides": {k: list(v_) for k, v_ in ps["valid_slot_sides"].items()},
                "rects": ps["blocked_rects"],
            }
            self.edge_to_pid[(int(u), int(v))] = pid
            self.edge_to_pid[(int(v), int(u))] = pid
        self.state = {pid: PassageState() for pid in self.passages}
        self.wait_since = {}                         # robot -> (pid, t0)
        self.wait_log = []                           # (robot, pid, direction, t0, t1)
        self.claims = 0
        self.overflow_events = 0
        self.log = []                                # (t, pid, event, direction, robots)

    # ------------------------------------------------------------------ #
    @staticmethod
    def direction(edge: tuple[int, int], src: int) -> int:
        return +1 if int(src) == edge[0] else -1

    def in_region(self, pid: str, q: np.ndarray) -> bool:
        ps = self.passages[pid]
        _, dist, inside = _project(ps["region"], q)
        return inside and dist < ps["region_hw"]

    def in_passage(self, pid: str, q: np.ndarray) -> bool:
        """Inside the single-lane corridor itself (mouth to mouth)."""
        ps = self.passages[pid]
        _, dist, inside = _project(ps["line"], q)
        return inside and dist < ps["hw"]

    def progress(self, pid: str, q: np.ndarray, d: int) -> float:
        ps = self.passages[pid]
        s, _, _ = _project(ps["region"], q)
        return s if d > 0 else ps["region_len"] - s

    def is_blocked(self, pid: str, d: int) -> bool:
        st = self.state[pid].status
        return self.enabled and st != IDLE and st != d

    # ------------------------------------------------------------------ #
    def update(self, pos: np.ndarray, intents: dict, active: np.ndarray, t: float):
        """Release, claim, admit, then mark blocked robots.  ``intents``: robot -> (pid, direction)."""
        if not self.enabled:
            return
        # 1. release admitted robots that left (or never needed) the passage
        for pid, st in self.state.items():
            if st.status == IDLE:
                continue
            for i in list(st.occupants):
                inside = bool(active[i]) and self.in_region(pid, pos[i])
                if inside:
                    st.entered.add(i)
                it = intents.get(i)
                wants_same = it is not None and it[0] == pid and it[1] == st.status
                # an occupant that now requests the reverse direction has completed its
                # traversal; it re-enters the competition as an ordinary requester
                wants_reverse = it is not None and it[0] == pid and it[1] != st.status
                if (not active[i]) or wants_reverse or (i in st.entered and not inside) or \
                        (not wants_same and not inside):
                    st.occupants.discard(i)
                    st.entered.discard(i)
            if not st.occupants:
                self.log.append((round(t, 1), pid, "release", st.status, []))
                st.status = IDLE
        # 2. requests: robots inside the region, plus registered waiters
        requests = {}
        for i, (pid, d) in intents.items():
            if not active[i] or i in self.state[pid].occupants:
                continue
            inside = self.in_region(pid, pos[i])
            w = self.wait_since.get(i)
            t0 = w[2] if (w is not None and w[0] == pid) else None
            if inside or t0 is not None:
                prog = self.progress(pid, pos[i], d) if inside else 0.0
                requests.setdefault(pid, []).append((i, d, t0, inside, prog))
        # 3. claim and admit
        for pid, cands in requests.items():
            st = self.state[pid]
            if st.status == IDLE:
                winner = min(cands, key=lambda c: (-c[4], c[0]))
                st.status = winner[1]
                self.claims += 1
                self.log.append((round(t, 1), pid, "claim", st.status, [winner[0]]))
            for i, d, t0, inside, _ in cands:
                if d != st.status:
                    continue
                if i not in st.occupants and self.log and self.log[-1][2] != "claim":
                    self.log.append((round(t, 1), pid, "follow", st.status, [i]))
                st.occupants.add(i)
                if inside:
                    st.entered.add(i)
        # 4. blocked robots
        self.blocked = {}
        for i, (pid, d) in intents.items():
            st = self.state[pid]
            if not active[i] or i in st.occupants or st.status == IDLE:
                continue
            if st.status != d:
                self.blocked[i] = (pid, d)
        # 5. waiting bookkeeping
        for i in range(self.n):
            it = self.blocked.get(i)
            if it is not None and i not in self.wait_since:
                self.wait_since[i] = (it[0], it[1], t)
            elif it is None and i in self.wait_since:
                pid, d, t0 = self.wait_since.pop(i)
                self.wait_log.append((i, pid, d, t0, t))
            elif it is not None and self.wait_since[i][0] != it[0]:
                pid, d, t0 = self.wait_since.pop(i)
                self.wait_log.append((i, pid, d, t0, t))
                self.wait_since[i] = (it[0], it[1], t)

    def close(self, t: float):
        for i, (pid, d, t0) in list(self.wait_since.items()):
            self.wait_log.append((i, pid, d, t0, t))
        self.wait_since.clear()

    # ------------------------------------------------------------------ #
    def blocked_robots(self, intents: dict, active: np.ndarray):
        """Robots whose passage is held by the opposite direction.

        Returns {robot: (pid, direction, source_node, mouth_xy)} and
        {robot: [blocked rectangle, ...]} (temporary passage cost for MPPI).
        Waiting references are parking spots of the source plaza assigned by
        the executor (nearest free spot to the mouth, ties by robot index), so
        waiting robots never stand in front of another corridor mouth.
        """
        blocked, rects = {}, {}
        if not self.enabled:
            return blocked, rects
        for i, (pid, d) in self.blocked.items():
            if active[i]:
                ps = self.passages[pid]
                src = ps["edge"][0] if d > 0 else ps["edge"][1]
                blocked[i] = (pid, d, src, np.asarray(ps["ends"][str(src)]["mouth"]))
                rects[i] = ps["rects"]
        return blocked, rects

    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        waits = [t1 - t0 for (_, _, _, t0, t1) in self.wait_log]
        return {
            "enabled": self.enabled,
            "direction_claims": self.claims,
            "wait_events": len(waits),
            "wait_total_s": float(np.sum(waits)) if waits else 0.0,
            "wait_max_s": float(np.max(waits)) if waits else 0.0,
            "wait_p95_s": float(np.percentile(waits, 95)) if waits else 0.0,
            "wait_mean_s": float(np.mean(waits)) if waits else 0.0,
            "queue_overflow_steps": int(self.overflow_events),
        }
