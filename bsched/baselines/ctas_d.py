"""CTAS-D (Fu et al., IEEE T-RO 2023, deterministic CTAS) for coalition scheduling.

An offline method: a joint species-flow program is solved with OR-Tools CP-SAT
and the flows are split into robot routes.  It plans with static travel times
(passage contention cannot be predicted offline); the plan is executed in the
environment by bsched.baselines.replay.
"""

import math
import time
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# CTAS-D as formulated by Fu et al. (IEEE T-RO 2023), Sec. III-C and IV
# ---------------------------------------------------------------------------
#
# CTAS-D is the CTAS mixed-integer program with the risk term h_i removed from
# the objective (Fu et al., Sec. V-C).  One joint model over all species:
#
#   graph per species k: start s_k (its depot) -> task nodes -> terminal u_k
#   x_kij  number of species-k robots on edge (i,j)       (Eq. 3)
#   r_kij  1 iff x_kij >= 1: x >= r, x <= n_k r           (Eq. 4)
#   flow conservation at every task node                  (Eq. 5)
#   sum_i x_k,s,i <= n_k                                  (Eq. 6)
#   y_kj <= sum_i x_k,s,i ;  y_kj = sum_i x_kij           (Eqs. 7-8)
#   q_i  start time of task i, SHARED by all species; for every used edge
#        r_kij = 1:  q_j >= q_i + t_ki + t_kij            (Eq. 11)
#   sum_k c_ka y_ki >= gamma_ia  for every required a     (Eq. 12, cumulative)
#   min  C_e sum b_kij x_kij + C_q sum_k q_{u_k}          (Eq. 14 without h_i)
#
# Mapping to this benchmark: travel time = energy = static shortest-path
# travel time; t_ki = task execution time (species independent);
# capabilities are binary and requirements are robot counts per capability,
# all cumulative (Eq. 13 not needed); no depot return, so t_{k,i,u_k} = 0 and
# q_{u_k} is the finish time of species k.  No energy limit (Eqs. 9-10 dropped).
# Task start times are bounded by the horizon T_max (a user time constraint,
# Sec. III-C-5).
#
# Implementation choices (not in the paper): the model is solved with OR-Tools
# CP-SAT instead of Gurobi; the big-M constraints (Eq. 11) are written as the
# equivalent enforcement literals; times are scaled to integers (0.01 units);
# x is integer, so the rounding step of Sec. IV-A (Eqs. 28-30) is the
# identity; species-k edges are restricted to tasks species k can contribute
# to (a robot visiting a task it cannot serve never helps under shortest-path
# distances).  C_e = 1, C_q = 10 (user-defined weights in the paper).
# Flow splitting into individual routes follows Sec. IV-B (Eqs. 31-34):
# min over splits of the maximum route energy.

CTAS_D_C_E = 1
CTAS_D_C_Q = 10
_TIME_SCALE = 100

# status of the last ctas_d_solve call (diagnostics)
LAST_CTAS_D_STATUS: Dict[str, object] = {}


def _ctas_d_milp(instance: dict, time_limit: float, num_workers: int):
    """Solve the CTAS-D program; returns (per-species edge flows, status)."""
    from ortools.sat.python import cp_model

    n_tasks = instance["n_tasks"]
    dist = instance["topo_dist_matrix"]
    task_nodes = instance["task_topo_nodes"]
    depot_nodes = instance["depot_topo_nodes"]
    caps = instance["species_capabilities"]
    n_per = instance["agents_per_species"]
    exec_times = instance["task_exec_times"]
    reqs = instance["task_requirements"]
    t_max = float(instance.get("max_time", 200.0))
    K = len(n_per)
    A = len(caps[0])

    def ti(v):
        return int(round(float(v) * _TIME_SCALE))

    horizon = ti(t_max)
    m = cp_model.CpModel()
    q = [m.NewIntVar(0, horizon, f"q{i}") for i in range(n_tasks)]          # Eq. 3
    max_e = max(ti(e) for e in exec_times) if n_tasks else 0
    q_u = [m.NewIntVar(0, horizon + max_e, f"qu{k}") for k in range(K)]

    S, U = "s", "u"
    flows = {}            # k -> {(i, j): (x, r)}
    y = {}                # (k, i) -> expr
    energy_terms = []
    for k in range(K):
        nk = int(n_per[k])
        tasks_k = [i for i in range(n_tasks)
                   if any(caps[k][a] and reqs[i][a] > 0 for a in range(A))]
        edges = {}
        for j in tasks_k:
            edges[(S, j)] = ti(dist[depot_nodes[k]][task_nodes[j]])
            edges[(j, U)] = 0
            for i in tasks_k:
                if i != j:
                    edges[(i, j)] = ti(dist[task_nodes[i]][task_nodes[j]])
        fk = {}
        for (i, j), b in edges.items():
            x = m.NewIntVar(0, nk, f"x{k}_{i}_{j}")
            r = m.NewBoolVar(f"r{k}_{i}_{j}")
            m.Add(x >= r)                                                     # Eq. 4
            m.Add(x <= nk * r)
            fk[(i, j)] = (x, r)
            energy_terms.append((b, x))
            # Eq. 11 (q_s = 0, t at the start node = 0)
            if i == S and j != U:
                m.Add(q[j] >= b).OnlyEnforceIf(r)
            elif j == U:
                m.Add(q_u[k] >= q[i] + ti(exec_times[i])).OnlyEnforceIf(r)
            else:
                m.Add(q[j] >= q[i] + ti(exec_times[i]) + b).OnlyEnforceIf(r)
        out_s = sum(x for (i, j), (x, _) in fk.items() if i == S)
        m.Add(out_s <= nk)                                                    # Eq. 6
        for j in tasks_k:
            inflow = sum(x for (a, b), (x, _) in fk.items() if b == j)
            outflow = sum(x for (a, b), (x, _) in fk.items() if a == j)
            m.Add(inflow == outflow)                                          # Eq. 5
            y[(k, j)] = inflow                                                # Eq. 8
            m.Add(inflow <= out_s)                                            # Eq. 7
        flows[k] = fk

    for i in range(n_tasks):                                                 # Eq. 12
        for a in range(A):
            need = int(math.ceil(reqs[i][a] - 1e-9))
            if need <= 0:
                continue
            terms = [y[(k, i)] for k in range(K) if caps[k][a] and (k, i) in y]
            if not terms:
                return None, "infeasible_capability"
            m.Add(sum(terms) >= need)

    m.Minimize(CTAS_D_C_E * sum(b * x for b, x in energy_terms)            # Eq. 14
               + CTAS_D_C_Q * sum(q_u))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = int(num_workers)
    solver.parameters.random_seed = 0
    status = solver.Solve(m)
    name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, name
    out = {k: {e: int(solver.Value(x)) for e, (x, _) in fk.items() if solver.Value(x) > 0}
           for k, fk in flows.items()}
    LAST_CTAS_D_STATUS.update(objective=solver.ObjectiveValue(),
                              bound=solver.BestObjectiveBound(),
                              wall=solver.WallTime())
    return out, name


def _split_flow(flow: Dict[Tuple, int], cost: Dict[Tuple, int], time_limit: float):
    """Sec. IV-B: split an integer s->u flow into unit paths minimizing the
    maximum path energy (Eqs. 31-34).  Returns a list of task sequences."""
    from ortools.sat.python import cp_model

    n_paths = sum(v for (i, _), v in flow.items() if i == "s")
    if n_paths == 0:
        return []
    edges = list(flow)
    nodes = {i for e in edges for i in e} - {"s", "u"}
    m = cp_model.CpModel()
    z = {(l, e): m.NewBoolVar(f"z{l}_{e}") for l in range(n_paths) for e in edges}
    for e in edges:                                                          # Eq. 32
        m.Add(sum(z[(l, e)] for l in range(n_paths)) == flow[e])
    for l in range(n_paths):
        for v in nodes:                                                      # Eq. 33
            m.Add(sum(z[(l, e)] for e in edges if e[1] == v)
                  == sum(z[(l, e)] for e in edges if e[0] == v))
        m.Add(sum(z[(l, e)] for e in edges if e[0] == "s") == 1)            # Eq. 34
    worst = m.NewIntVar(0, sum(cost[e] * flow[e] for e in edges) + 1, "worst")
    for l in range(n_paths):                                                 # Eq. 31
        m.Add(worst >= sum(cost[e] * z[(l, e)] for e in edges))
    for l in range(n_paths - 1):  # symmetry: order paths by energy
        m.Add(sum(cost[e] * z[(l, e)] for e in edges)
              >= sum(cost[e] * z[(l + 1, e)] for e in edges))
    m.Minimize(worst)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = 0
    status = solver.Solve(m)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        chosen = [[e for e in edges if solver.Value(z[(l, e)])] for l in range(n_paths)]
    else:  # plain decomposition fallback (always exists for an acyclic flow)
        rest = dict(flow)
        chosen = []
        for _ in range(n_paths):
            path, v = [], "s"
            while v != "u":
                e = next(e for e in edges if e[0] == v and rest[e] > 0)
                rest[e] -= 1
                path.append(e)
                v = e[1]
            chosen.append(path)
    routes = []
    for path in chosen:
        nxt = {a: b for a, b in path}
        seq, v = [], nxt["s"]
        while v != "u":
            seq.append(v)
            v = nxt[v]
        routes.append(seq)
    return routes


def ctas_d_solve(instance: dict, time_limit: float = 120.0, num_workers: int = 16):
    """CTAS-D (Fu et al., T-RO 2023): joint species-flow program + flow split.

    time_limit bounds the main program; flow splitting gets a small extra
    budget.  If no feasible program solution is found within the limit the
    plan is empty (every task unserved).  Returns the plan
    {robot: [task, ...]}; the solver status is in LAST_CTAS_D_STATUS.
    """
    t0 = time.time()
    LAST_CTAS_D_STATUS.clear()
    n_per = instance["agents_per_species"]
    n_agents = sum(n_per)
    assignment: Dict[int, List[int]] = {a: [] for a in range(n_agents)}
    flows, status = _ctas_d_milp(instance, time_limit, num_workers)
    LAST_CTAS_D_STATUS["status"] = status
    if flows is not None:
        dist = instance["topo_dist_matrix"]
        tn = instance["task_topo_nodes"]
        offset = 0
        for k, nk in enumerate(n_per):
            fk = flows.get(k, {})
            cost = {}
            for (i, j) in fk:
                if i == "s":
                    cost[(i, j)] = int(round(dist[instance["depot_topo_nodes"][k]][tn[j]] * _TIME_SCALE))
                elif j == "u":
                    cost[(i, j)] = 0
                else:
                    cost[(i, j)] = int(round(dist[tn[i]][tn[j]] * _TIME_SCALE))
            routes = _split_flow(fk, cost, time_limit=max(1.0, 0.1 * time_limit))
            for l, seq in enumerate(routes[:nk]):
                assignment[offset + l] = list(seq)
            offset += nk
    LAST_CTAS_D_STATUS["total_wall"] = time.time() - t0
    return assignment
