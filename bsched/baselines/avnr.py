"""AVNR: Adaptive Variable Neighborhood Race (Vieira, PhD thesis, UFRJ/COPPE
2021, Sec. 4.3; Vieira, Ribeiro & Bahiense, Comput. Oper. Res. 153, 2023),
adapted to heterogeneous multi-robot coalition scheduling.

Kept from the original (thesis section in brackets):
  * race over a shrinking population: warm-up, initial population of
    4*mu_base solutions, per step survival selection -> one IOS run per
    survivor -> offspring added; mu_base, eps_elite, n1, n2 change linearly
    over the steps; Itr_step from Eqs. 4.16-4.18                  [4.3.13]
  * Iterated Oscillating Search (Algorithm 15): roulette-selected removal and
    insertion operators, local search every rho iterations, sprom reset,
    final repair                                                   [4.3.11]
  * adaptive layer, Eq. 4.14, scores (15, 10), alpha_A = 0.15, w0 = 5 [4.3.10]
  * removal framework (Algorithm 14) with Shaw x3, ACUT, worst and random
    removal; random-greedy, partial-greedy and partial-regret insertion [4.3.7]
  * local search RI (moves SM1 with (na,nb) in {(1,0),(2,0),(1,1),(2,1),(2,2)}
    incl. permutations, SM2, SM3) and PI, repair with 10x / 100x penalty [4.3.8]
  * penalised cost with oscillating penalty weight (w-, w+) = (0.75, 1.12)
    and violation tolerance xi_v                                     [4.3.1]
  * survival selection by biased fitness BS = CR + (1 - mu_elite/mu) DR,
    clones first, solution distance from edge multisets and fleet
    assignment                                                   [4.3.4-4.3.5]
  * random Fix initial solutions improved by local search (3|U| moves) [4.3.9]
  * parameter values of Table 4.2.

Adaptations to this task (the original is a periodic multi-trip VRP):
  * client -> task; vehicle type -> robot species (site dependency ->
    capability compatibility); depot -> species start node.  Periods, trips,
    load and duration limits do not exist, so the delivery-pattern step (PI's
    pattern part), single-swap step SI, periodic distance and the Split
    algorithm are dropped.
  * coalition tasks: a task is removed from, and inserted into, all of its
    member routes at once; insertion staffs it greedily until the summed
    member capabilities cover the requirement vector.
  * objective: static (contention-free) makespan with coalition
    synchronisation, ties broken by eps * total completion time; violation =
    uncovered / unfinished (deadlocked) requirement units, penalised by omega.
  * ACUT: route duration per unit of execution work replaces cost per load.
  * Shaw relatedness: distance, execution time, requirement vector replace
    distance, demand, visit frequency.
  * Python speed: warm-up capped at 10% of the time limit and the initial
    population at 25% (the original runs 2000 warm-up iterations in C over a
    budget of minutes); Eq. 4.16 uses the time left after both; the final
    population size is min(mu_F, ceil(mu_0/2)) so the race always shrinks; IOS
    continues on the best solution if time remains after the last step;
    after each step the number of remaining steps is cut to what fits in the
    time left at the measured step time (linear schedules re-spaced); greed level kappa = max(2, ceil(|U|/100)) so that
    partial greedy / regret stay distinct from random greedy on 30-50 tasks;
    local-search moves are screened by a route-duration proxy before full
    evaluation; removal selectivity p = 6 (Shaw) / 3 (others) after Ropke &
    Pisinger (2006), which the thesis follows.
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter
from typing import Dict, List, Optional

PARAMS = dict(
    n1_0=0.10, n1_F=0.06, n2_0=0.28, n2_F=0.11,
    elite_0=0.19, elite_F=0.79, close=0.15, zeta=0.7, mu_F=14,
    xi_v=0.055, rho=45, alpha=0.15, eta_base=35, xi_D=0.18,
    p_repair=0.5, w0=5.0, itr_warm=2000, score_best=15.0, score_better=10.0,
    w_minus=0.75, w_plus=1.12,
    warm_frac=0.10, init_frac=0.25, eps_tot=1e-3, p_shaw=6.0, p_other=3.0,
)
SHAW_THETA = [(0.6, 0.25, 0.10), (1.0, 0.1, 0.0), (0.0, 1.0, 0.0)]  # RO1-RO3
INF = float("inf")


class _Deadline(Exception):
    pass


# ---------------------------------------------------------------------------
# Problem data and evaluation
# ---------------------------------------------------------------------------


class Problem:
    def __init__(self, inst: dict):
        self.n = int(inst["n_tasks"])
        dist = inst["topo_dist_matrix"]
        tn = inst["task_topo_nodes"]
        dn = inst["depot_topo_nodes"]
        caps = inst["species_capabilities"]
        nper = inst["agents_per_species"]
        n = self.n
        self.K = len(caps[0])
        self.req = [[int(math.ceil(float(r) - 1e-9)) for r in row]
                    for row in inst["task_requirements"]]
        self.req_units = [max(1, sum(r)) for r in self.req]
        self.species, self.caps, starts = [], [], []
        for sp, cnt in enumerate(nper):
            for _ in range(int(cnt)):
                self.species.append(sp)
                self.caps.append([1 if c else 0 for c in caps[sp]])
                starts.append(dn[sp])
        self.A = len(self.species)
        self.n_species = len(nper)
        self.D = [[float(dist[tn[i]][tn[j]]) for j in range(n)] for i in range(n)]
        self.S = [[float(dist[starts[a]][tn[j]]) for j in range(n)] for a in range(self.A)]
        self.ex = [float(e) for e in inst["task_exec_times"]]
        self.arr = [0.0] * n                     # all tasks are released at t = 0
        self.useful = [[any(self.caps[a][k] and self.req[i][k] > 0 for k in range(self.K))
                        for i in range(n)] for a in range(self.A)]
        dmax = max([max(r) for r in self.D] + [max(r) for r in self.S] + [1e-9])
        self.Dmax = dmax
        self.Erange = max(max(self.ex) - min(self.ex), 1e-9)
        rmax = max(sum(abs(a - b) for a, b in zip(self.req[i], self.req[j]))
                   for i in range(n) for j in range(n)) or 1
        self.Rrange = float(rmax)
        # Algorithm 12: neighbours within xi_D * Dmax, at least eta_base
        self.near = []
        for i in range(n):
            order = sorted((j for j in range(n) if j != i), key=lambda j: self.D[i][j])
            close = sum(1 for j in order if self.D[i][j] < PARAMS["xi_D"] * dmax)
            self.near.append(order[:max(close, min(PARAMS["eta_base"], len(order)))])

    def d(self, a: int, prev: int, i: int) -> float:
        return self.S[a][i] if prev < 0 else self.D[prev][i]

    def evaluate(self, routes: List[List[int]], sched: bool = False):
        """Static makespan with coalition synchronisation.

        Returns (makespan, total completion, violation units, finish times).
        A coalition task starts when all planned members have arrived; a plan
        in which robots wait on each other forever is deadlocked and its
        unfinished tasks count as violations, as do uncovered requirements
        and unassigned tasks.
        """
        n, A = self.n, self.A
        members = [[] for _ in range(n)]
        for a, r in enumerate(routes):
            for i in r:
                members[i].append(a)
        viol = 0
        for i in range(n):
            m = members[i]
            if not m:
                viol += self.req_units[i]
                continue
            req = self.req[i]
            for k in range(self.K):
                if req[k] > 0:
                    prov = 0
                    for a in m:
                        prov += self.caps[a][k]
                    if prov < req[k]:
                        viol += req[k] - prov
        t = [0.0] * A
        pos = [0] * A
        loc = [-1] * A
        fin = [[0.0] * len(r) for r in routes] if sched else None
        pend: Dict[int, List[float]] = {}
        progress = True
        S, D, ex, arr = self.S, self.D, self.ex, self.arr
        while progress:
            progress = False
            for a in range(A):
                r = routes[a]
                while pos[a] < len(r):
                    i = r[pos[a]]
                    m = members[i]
                    if len(m) > 1 and a in pend.get(i, ()):  # waiting
                        break
                    start = t[a] if t[a] >= arr[i] else arr[i]
                    arrival = start + (S[a][i] if loc[a] < 0 else D[loc[a]][i])
                    loc[a] = i
                    progress = True
                    if len(m) == 1:
                        t[a] = arrival + ex[i]
                        if sched:
                            fin[a][pos[a]] = t[a]
                        pos[a] += 1
                        continue
                    p = pend.setdefault(i, {})
                    p[a] = arrival
                    t[a] = arrival
                    if len(p) < len(m):
                        break
                    f = max(p.values()) + ex[i]
                    del pend[i]
                    for b in m:
                        t[b] = f
                        if sched:
                            fin[b][pos[b]] = f
                        pos[b] += 1
        unfinished = set()
        for a in range(A):
            for i in routes[a][pos[a]:]:
                unfinished.add(i)
        for i in unfinished:
            viol += self.req_units[i]
        ms = max(t) if t else 0.0
        return ms, sum(t), viol, fin


class Sol:
    __slots__ = ("routes", "ms", "tot", "viol", "fin", "_edges", "_fleet")

    def __init__(self, routes, prob: Problem, sched=True):
        self.routes = routes
        self.ms, self.tot, self.viol, self.fin = prob.evaluate(routes, sched=sched)
        self._edges = None
        self._fleet = None

    def cost(self, omega: float) -> float:
        return self.ms + PARAMS["eps_tot"] * self.tot + omega * self.viol

    @property
    def feasible(self) -> bool:
        return self.viol == 0

    def copy_routes(self):
        return [list(r) for r in self.routes]


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


class AVNR:
    def __init__(self, inst: dict, time_limit: float, rng: random.Random):
        self.P = Problem(inst)
        self.rng = rng
        self.t0 = time.time()
        self.T = float(time_limit)
        self.deadline = self.t0 + self.T
        P = self.P
        # initial penalty: about the makespan contribution of one task
        self.omega = P.Dmax + max(P.ex)
        self.n_rem, self.n_ins = 6, 3
        self.w_rem = [PARAMS["w0"]] * self.n_rem
        self.w_ins = [PARAMS["w0"]] * self.n_ins
        self._reset_scores()
        self.n1, self.n2 = PARAMS["n1_0"], PARAMS["n2_0"]
        self.kappa = max(2, math.ceil(P.n / 100))
        self.n_evals = 0
        self.sbest: Optional[Sol] = None
        self.trace = {}

    # -- helpers -----------------------------------------------------------

    def _check(self):
        if time.time() > self.deadline:
            raise _Deadline

    def _sol(self, routes) -> Sol:
        self.n_evals += 1
        return Sol(routes, self.P)

    def _reset_scores(self):
        self.sc_rem = [0.0] * self.n_rem
        self.cnt_rem = [0] * self.n_rem
        self.sc_ins = [0.0] * self.n_ins
        self.cnt_ins = [0] * self.n_ins

    def _update_weights(self):  # Eq. 4.14
        al = PARAMS["alpha"]
        for w, sc, cnt in ((self.w_rem, self.sc_rem, self.cnt_rem),
                           (self.w_ins, self.sc_ins, self.cnt_ins)):
            for o in range(len(w)):
                if cnt[o] > 0:
                    w[o] = (1 - al) * w[o] + al * sc[o] / cnt[o]
        self._reset_scores()

    def _roulette(self, w):
        x = self.rng.random() * sum(w)
        for o, wo in enumerate(w):
            x -= wo
            if x <= 0:
                return o
        return len(w) - 1

    def _update_penalty(self, s: Sol):  # Sec. 4.3.1, AVNR rule
        if s.feasible:
            self.omega *= PARAMS["w_minus"]
        elif s.viol / max(1, sum(self.P.req_units)) > PARAMS["xi_v"]:
            self.omega *= PARAMS["w_plus"]
        self.omega = max(self.omega, 1e-3)

    @staticmethod
    def _better_bs(s: Sol, best: Optional[Sol], omega) -> bool:  # Eq. 4.15
        if best is None:
            return True
        if s.feasible and not best.feasible:
            return True
        if s.feasible == best.feasible:
            return s.cost(omega) < best.cost(omega) - 1e-9
        return False

    # -- initial solution (Sec. 4.3.9, Fix phase) --------------------------

    def random_solution(self) -> Sol:
        P, rng = self.P, self.rng
        routes = [[] for _ in range(P.A)]
        for i in range(P.n):
            residual = list(P.req[i])
            chosen = []
            while any(r > 0 for r in residual):
                cand = [a for a in range(P.A) if a not in chosen
                        and any(P.caps[a][k] and residual[k] > 0 for k in range(P.K))]
                if not cand:
                    break
                a = rng.choice(cand)
                chosen.append(a)
                for k in range(P.K):
                    residual[k] -= P.caps[a][k]
            for a in chosen:
                routes[a].append(i)
        for r in routes:
            rng.shuffle(r)
        return self._sol(routes)

    # -- removal (Sec. 4.3.7, Algorithm 14) --------------------------------

    def _assigned(self, s: Sol):
        seen = set()
        for r in s.routes:
            seen.update(r)
        return sorted(seen)

    def remove(self, s: Sol, op: int) -> (List[List[int]], List[int]):
        P, rng = self.P, self.rng
        C = self._assigned(s)
        if not C:
            return s.copy_routes(), []
        n_rm = max(1, int(round(rng.uniform(self.n1, self.n2) * len(C))))
        n_rm = min(n_rm, len(C))
        if op == 5:  # RO6 random
            L = rng.sample(C, n_rm)
        else:
            if op <= 2:  # RO1-RO3 Shaw
                th = SHAW_THETA[op]
                seed = rng.choice(C)
                w = {v: th[0] * P.D[seed][v] / P.Dmax
                     + th[1] * abs(P.ex[seed] - P.ex[v]) / P.Erange
                     + th[2] * sum(abs(x - y) for x, y in zip(P.req[seed], P.req[v])) / P.Rrange
                     for v in C}
                w[seed] = -1.0
                p = PARAMS["p_shaw"]
            elif op == 3:  # RO4 ACUT: route duration per unit of work
                ratio = []
                for a, r in enumerate(s.routes):
                    work = sum(P.ex[i] for i in r)
                    ratio.append((s.fin[a][-1] / work) if r and work > 0 else 0.0)
                acc = {v: [] for v in C}
                for a, r in enumerate(s.routes):
                    for i in r:
                        acc[i].append(ratio[a])
                w = {v: -sum(x) / len(x) for v, x in acc.items()}
                p = PARAMS["p_other"]
            else:  # RO5 worst removal: average saving per service
                base = s.ms + PARAMS["eps_tot"] * s.tot
                w = {}
                for v in C:
                    self._check()
                    routes = [[i for i in r if i != v] for r in s.routes]
                    ms, tot, _, _ = P.evaluate(routes)
                    self.n_evals += 1
                    n_serv = sum(1 for r in s.routes if v in r)
                    w[v] = -(base - (ms + PARAMS["eps_tot"] * tot)) / n_serv
                p = PARAMS["p_other"]
            rank = sorted(C, key=lambda v: w[v])
            L = []
            for _ in range(n_rm):
                idx = int(math.floor((rng.random() ** p) * len(rank)))
                L.append(rank.pop(min(idx, len(rank) - 1)))
        Ls = set(L)
        return [[i for i in r if i not in Ls] for r in s.routes], L

    # -- insertion (Sec. 4.3.7) --------------------------------------------

    def _positions(self, routes, fin, a, i):
        """Candidate insertion positions of task i in route a with proxies."""
        P = self.P
        r = routes[a]
        out = []
        for p in range(len(r) + 1):
            prev = r[p - 1] if p > 0 else -1
            nxt = r[p] if p < len(r) else None
            dprev = P.d(a, prev, i)
            delta = dprev + P.ex[i]
            if nxt is not None:
                delta += P.D[i][nxt] - P.d(a, prev, nxt)
            ready = fin[a][p - 1] if p > 0 else 0.0
            out.append((p, delta, ready + dprev))
        return out

    def insertion_options(self, routes, i, omega, k_opts=3):
        """Up to k_opts complete insertions of task i, as (cost, routes)."""
        P = self.P
        cur = Sol(routes, P)
        self.n_evals += 1
        fin = cur.fin
        agent_fin = [fin[a][-1] if routes[a] else 0.0 for a in range(P.A)]
        cand_routes = []
        single = sum(P.req[i]) <= 1
        if single:
            scored = []
            for a in range(P.A):
                if not P.useful[a][i]:
                    continue
                for p, delta, _ in self._positions(routes, fin, a, i):
                    scored.append((max(cur.ms, agent_fin[a] + delta), delta, a, p))
            scored.sort()
            for _, _, a, p in scored[:k_opts]:
                nr = [list(r) for r in routes]
                nr[a].insert(p, i)
                cand_routes.append(nr)
        else:
            pos_cache = {a: self._positions(routes, fin, a, i)
                         for a in range(P.A) if P.useful[a][i]}

            def best_for(a, start):
                return min(((max(start, arr), delta, a, p) for p, delta, arr in pos_cache[a]))

            first = sorted(best_for(a, 0.0) for a in pos_cache)
            for f in first[:k_opts]:
                chosen = {f[2]: f[3]}
                residual = [P.req[i][k] - P.caps[f[2]][k] for k in range(P.K)]
                start = f[0]
                while any(x > 0 for x in residual):
                    opts = [best_for(a, start) for a in pos_cache if a not in chosen
                            and any(P.caps[a][k] and residual[k] > 0 for k in range(P.K))]
                    if not opts:
                        break
                    b = min(opts)
                    chosen[b[2]] = b[3]
                    start = b[0]
                    for k in range(P.K):
                        residual[k] -= P.caps[b[2]][k]
                nr = [list(r) for r in routes]
                for a, p in chosen.items():
                    nr[a].insert(p, i)
                cand_routes.append(nr)
        out = []
        for nr in cand_routes:
            s = self._sol(nr)
            out.append((s.cost(omega), s))
        out.sort(key=lambda x: x[0])
        return out

    def insert(self, routes, L, op, omega) -> Sol:
        rng = self.rng
        L = list(L)
        if not L:
            return self._sol(routes)
        s = None
        if op == 0:  # IO1 random greedy
            rng.shuffle(L)
            for i in L:
                self._check()
                opts = self.insertion_options(routes, i, omega)
                s = opts[0][1]
                routes = s.routes
            return s
        while L:  # IO2 partial greedy / IO3 partial 2-regret
            self._check()
            A = rng.sample(L, min(self.kappa, len(L)))
            best = None
            for i in A:
                opts = self.insertion_options(routes, i, omega)
                if op == 1:
                    key = opts[0][0]
                else:
                    key = -(opts[1][0] - opts[0][0]) if len(opts) > 1 else -INF
                if best is None or key < best[0]:
                    best = (key, i, opts[0][1])
            _, i, s = best
            routes = s.routes
            L.remove(i)
        return s

    # -- local search (Sec. 4.3.8) -----------------------------------------

    def _route_dur(self, a, r):
        P = self.P
        if not r:
            return 0.0
        d = P.S[a][r[0]] + P.ex[r[0]]
        for x, y in zip(r, r[1:]):
            d += P.D[x][y] + P.ex[y]
        return d

    def _valid(self, a, r):
        P = self.P
        return len(set(r)) == len(r) and all(P.useful[a][i] for i in r)

    def _try(self, s: Sol, changes, omega, base_cost):
        """changes: {agent: new_route}. Proxy screen, then full evaluation."""
        old = [self._route_dur(a, s.routes[a]) for a in changes]
        new = [self._route_dur(a, r) for a, r in changes.items()]
        if not (sum(new) < sum(old) - 1e-9 or max(new) < max(old) - 1e-9):
            return None
        for a, r in changes.items():
            if not self._valid(a, r):
                return None
        routes = list(s.routes)
        for a, r in changes.items():
            routes[a] = r
        t = self._sol([list(r) for r in routes])
        return t if t.cost(omega) < base_cost - 1e-9 else None

    def _ri(self, s: Sol, omega) -> Optional[Sol]:
        """Route improvement: first improving SM1/SM2/SM3 move."""
        P, rng = self.P, self.rng
        base = s.cost(omega)
        occ = {}
        for a, r in enumerate(s.routes):
            for idx, i in enumerate(r):
                occ.setdefault(i, []).append((a, idx))
        us = list(occ)
        rng.shuffle(us)
        for u in us:
            self._check()
            a, iu = rng.choice(occ[u])
            targets = [(rng.choice(occ[v])) for v in P.near[u] if v in occ]
            targets += [(b, 0) for b in range(P.A)]  # route starts
            rng.shuffle(targets)
            ra = s.routes[a]
            for b, jv in targets:
                rb = s.routes[b]
                moves = []
                for na, nb in ((1, 0), (2, 0), (1, 1), (2, 1), (2, 2)):
                    if iu + na > len(ra) or jv + nb > len(rb):
                        continue
                    segA, segB = ra[iu:iu + na], rb[jv:jv + nb]
                    for sa in ([segA, segA[::-1]] if na == 2 else [segA]):
                        for sb in ([segB, segB[::-1]] if nb == 2 else [segB]):
                            if a != b:
                                moves.append({a: ra[:iu] + sb + ra[iu + na:],
                                              b: rb[:jv] + sa + rb[jv + nb:]})
                            elif iu + na <= jv:
                                moves.append({a: ra[:iu] + sb + ra[iu + na:jv] + sa + ra[jv + nb:]})
                            elif jv + nb <= iu:
                                moves.append({a: ra[:jv] + sa + ra[jv + nb:iu] + sb + ra[iu + na:]})
                if a != b:
                    moves.append({a: ra[:iu] + rb[jv:], b: rb[:jv] + ra[iu:]})        # SM2
                    moves.append({a: ra[:iu] + rb[:jv], b: ra[iu:] + rb[jv:]})        # SM3
                elif iu + 1 < jv:
                    moves.append({a: ra[:iu] + ra[iu:jv][::-1] + ra[jv:]})            # SM3 (same route)
                rng.shuffle(moves)
                for mv in moves:
                    t = self._try(s, mv, omega, base)
                    if t is not None:
                        return t
        return None

    def _pi(self, s: Sol, omega) -> Optional[Sol]:
        """Remove each task and reinsert it at its best position."""
        rng = self.rng
        base = s.cost(omega)
        us = self._assigned(s)
        rng.shuffle(us)
        for u in us:
            self._check()
            routes = [[i for i in r if i != u] for r in s.routes]
            c, t = self.insertion_options(routes, u, omega)[0]
            if c < base - 1e-9:
                return t
        return None

    def local_search(self, s: Sol, omega, max_impr=None) -> Sol:
        if max_impr is None:
            max_impr = 3 * self.P.n
        steps = [self._ri, self._pi]
        k = self.rng.randrange(2)
        fails, impr = 0, 0
        while fails < 2 and impr < max_impr:
            t = steps[k](s, omega)
            if t is None:
                fails += 1
            else:
                s, fails, impr = t, 0, impr + 1
            k = 1 - k
        return s

    def repair(self, s: Sol) -> Sol:
        for mult in (10.0, 100.0):
            s = self.local_search(s, self.omega * mult)
            if s.feasible:
                break
        return s

    # -- IOS (Algorithm 15) ------------------------------------------------

    def ios(self, sprom: Sol, N: int) -> (Sol, int):
        rho = PARAMS["rho"]
        sbest = scurr = None
        prom_cost = INF
        it = 0
        try:
            for it in range(1, N + 1):
                self._check()
                o_rem = self._roulette(self.w_rem)
                o_ins = self._roulette(self.w_ins)
                routes, L = self.remove(sprom, o_rem)
                saux = self.insert(routes, L, o_ins, self.omega)
                self.cnt_rem[o_rem] += 1
                self.cnt_ins[o_ins] += 1
                c = saux.cost(self.omega)
                gb = self.sbest
                if saux.feasible and (gb is None or not gb.feasible
                                      or c < gb.cost(self.omega) - 1e-9):
                    self.sc_rem[o_rem] += PARAMS["score_best"]
                    self.sc_ins[o_ins] += PARAMS["score_best"]
                elif c < prom_cost - 1e-9:
                    self.sc_rem[o_rem] += PARAMS["score_better"]
                    self.sc_ins[o_ins] += PARAMS["score_better"]
                if c <= prom_cost:
                    sprom, prom_cost = saux, c
                if it % rho == 0:
                    saux = self.local_search(sprom, self.omega)
                    prom_cost = INF
                if saux.feasible and (sbest is None or saux.cost(self.omega) <= sbest.cost(self.omega)):
                    sbest = saux
                if scurr is None or saux.cost(self.omega) <= scurr.cost(self.omega):
                    scurr = saux
                if self._better_bs(saux, self.sbest, self.omega):
                    self.sbest = saux
                if it % rho == 0:
                    self._update_penalty(scurr)
        except _Deadline:
            pass
        if scurr is None:
            return sprom, it
        try:
            if sbest is None:
                sbest = scurr
                if self.rng.random() < PARAMS["p_repair"]:
                    sbest = self.repair(sbest)
            elif scurr.cost(self.omega) < sbest.cost(self.omega):
                r = self.repair(scurr)
                if r.feasible and r.cost(self.omega) <= sbest.cost(self.omega):
                    sbest = r
        except _Deadline:
            pass
        if self._better_bs(sbest, self.sbest, self.omega):
            self.sbest = sbest
        return sbest, it

    # -- population management (Sec. 4.3.4-4.3.5) --------------------------

    def _edges(self, s: Sol):
        if s._edges is None:
            P = self.P
            e = Counter()
            for a, r in enumerate(s.routes):
                prev = ("s", P.species[a])
                for i in r:
                    e[(prev, i)] += 1
                    prev = i
            s._edges = e
            f = Counter()
            for a, r in enumerate(s.routes):
                for i in r:
                    f[(i, P.species[a])] += 1
            s._fleet = f
        return s._edges, s._fleet

    def distance(self, s1: Sol, s2: Sol) -> float:
        e1, f1 = self._edges(s1)
        e2, f2 = self._edges(s2)
        n1, n2 = sum(e1.values()), sum(e2.values())
        common = sum(min(c, e2[k]) for k, c in e1.items())
        dr = 1.0 - 2.0 * common / max(1, n1 + n2)
        keys = set(f1) | set(f2)
        df = sum(abs(f1[k] - f2[k]) for k in keys) / max(1, sum(f1.values()) + sum(f2.values()))
        return (dr + df) / 2.0

    def select_survivals(self, pop: List[Sol], mu_base: int, eps_elite: float) -> List[Sol]:
        om = self.omega
        cache = {}

        def dist(x, y):
            k = (id(x), id(y)) if id(x) < id(y) else (id(y), id(x))
            if k not in cache:
                cache[k] = self.distance(x, y)
            return cache[k]

        pop = sorted(pop, key=lambda s: s.cost(om))
        kept = []
        for s in pop:  # clones first
            if all(dist(s, t) > 0 for t in kept):
                kept.append(s)
        clones = [s for s in pop if s not in kept]
        while len(kept) < mu_base and clones:
            kept.append(clones.pop(0))
        pop = kept
        n_close = max(1, math.ceil(PARAMS["close"] * mu_base))
        mu_elite = math.ceil(eps_elite * mu_base)
        while len(pop) > mu_base:
            m = len(pop)
            cr = {id(s): r for r, s in enumerate(sorted(pop, key=lambda s: s.cost(om)), 1)}
            div = {}
            for s in pop:
                ds = sorted(dist(s, t) for t in pop if t is not s)
                div[id(s)] = sum(ds[:n_close]) / max(1, min(n_close, len(ds)))
            dr = {id(s): r for r, s in enumerate(sorted(pop, key=lambda s: -div[id(s)]), 1)}
            bs = {id(s): cr[id(s)] + (1 - mu_elite / m) * dr[id(s)] for s in pop}
            worst = max(pop, key=lambda s: bs[id(s)])
            pop.remove(worst)
        return pop

    # -- AVNR (Algorithm 17) -----------------------------------------------

    def run(self, initial_routes=None) -> Sol:
        P, rho = self.P, PARAMS["rho"]
        try:
            s0 = self._sol(initial_routes) if initial_routes is not None else self.random_solution()
            self.sbest = s0
            # warm-up (capped at warm_frac of the time limit)
            saved = self.deadline
            self.deadline = self.t0 + PARAMS["warm_frac"] * self.T
            t_w0 = time.time()
            s, itr_warm = self.ios(s0, PARAMS["itr_warm"])
            self.deadline = saved
            t_warm = max(time.time() - t_w0, 1e-3)
            self._update_weights()
            # Eq. 4.16 with the time left for the race itself (after the
            # initial-population budget)
            remaining = self.deadline - time.time() - PARAMS["init_frac"] * self.T
            mu0 = max(1, math.ceil(math.sqrt(max(itr_warm, 1) * max(remaining, 0)
                                             / (PARAMS["zeta"] * rho * t_warm))))
            # the race must shrink: at Python speed mu0 is below Table 4.2's
            # final size, so the final size is capped at half of mu0
            mu_F = min(PARAMS["mu_F"], max(1, math.ceil(mu0 / 2)))
            n_steps = max(1, math.ceil(mu0 * PARAMS["zeta"]))
            self.trace = dict(itr_warm=itr_warm, t_warm=round(t_warm, 2), mu0=mu0,
                              n_steps=n_steps, steps_done=0, init_pop=0, tail_ios=0)
            # initial population: 4 mu0 random solutions + LS (3|U| moves)
            pop = [self.sbest]
            init_deadline = self.t0 + (PARAMS["warm_frac"] + PARAMS["init_frac"]) * self.T
            saved = self.deadline
            self.deadline = min(saved, init_deadline)
            try:
                for _ in range(4 * mu0):
                    x = self.local_search(self.random_solution(), self.omega, 3 * P.n)
                    pop.append(x)
                    if self._better_bs(x, self.sbest, self.omega):
                        self.sbest = x
            except _Deadline:
                pass
            self.deadline = saved
            self.trace["init_pop"] = len(pop) - 1
            self.trace["t_init"] = round(time.time() - self.t0, 2)
            itr_step, n_itr, t_step = rho, None, None
            step = 0
            while step < n_steps:
                step += 1
                self._check()
                fr = step / n_steps
                mu_base = max(1, int(round(mu0 + fr * (mu_F - mu0))))
                eps_elite = PARAMS["elite_0"] + fr * (PARAMS["elite_F"] - PARAMS["elite_0"])
                self.n1 = PARAMS["n1_0"] + fr * (PARAMS["n1_F"] - PARAMS["n1_0"])
                self.n2 = PARAMS["n2_0"] + fr * (PARAMS["n2_F"] - PARAMS["n2_0"])
                if step > 1 and n_itr and t_step:
                    left = max(self.deadline - time.time(), 0.0)
                    itr_step = rho * max(1, math.ceil(
                        n_itr * left / (t_step * max(1, n_steps - step + 1) * rho * mu_base)))
                pop = self.select_survivals(pop, mu_base, eps_elite)
                ts, n_itr = time.time(), 0
                for s in list(pop):
                    self._check()
                    s2, used = self.ios(s, itr_step)
                    n_itr += used
                    pop.append(s2)
                t_step = time.time() - ts
                self._update_weights()
                self.trace["steps_done"] = step
                # schedule correction: the steps left must fit in the time
                # left at the measured step time (IOS calls carry LS/repair
                # overhead the warm-up rate does not capture)
                left = max(self.deadline - time.time(), 0.0)
                fit = int(left // max(t_step, 1e-3))
                if step + fit < n_steps:
                    n_steps = max(step + fit, step)
                    self.trace["n_steps_final"] = n_steps
                self.trace.setdefault("steps", []).append((mu_base, len(pop), itr_step))
            self.trace["t_race_end"] = round(time.time() - self.t0, 2)
            # time left after the last step (Itr_step is an estimate):
            # keep applying IOS to the best solution until the time limit
            while True:
                self._check()
                self.trace["tail_ios"] += 1
                self.ios(self.sbest, itr_step)
        except _Deadline:
            pass
        return self.sbest


def avnr_race_solve(instance: dict, time_limit: float = 30.0,
                    initial_assignment: Optional[Dict[int, List[int]]] = None,
                    seed: Optional[int] = None):
    """Returns (best Sol, assignment dict, solver stats)."""
    rng = random.Random(seed if seed is not None else random.random())
    solver = AVNR(instance, time_limit, rng)
    init = None
    if initial_assignment is not None:
        init = [list(initial_assignment.get(a, [])) for a in range(solver.P.A)]
    best = solver.run(init)
    assignment = {a: list(r) for a, r in enumerate(best.routes)}
    stats = dict(n_evals=solver.n_evals, feasible=best.feasible, static_ms=best.ms,
                 wall=time.time() - solver.t0, trace=solver.trace)
    return best, assignment, stats


def avnr_solve(instance: dict, time_limit: float = 30.0):
    """Plan {robot: [task, ...]} found within time_limit seconds.

    The search seed is drawn from the module-level ``random`` state, so callers
    that seed ``random`` repeat the search (up to the wall-clock limit)."""
    _, assignment, _ = avnr_race_solve(instance, time_limit=time_limit, seed=random.randrange(2 ** 31))
    return assignment
