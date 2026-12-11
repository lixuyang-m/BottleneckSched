"""Greedy baseline: the earliest available robot takes the nearest task it can contribute to.

Planning uses static shortest-path travel times; the plan is then executed in
the environment (``bsched.baselines.replay``), where passage contention applies.
"""

from __future__ import annotations

from typing import Dict, List


def get_agent_species(agent_idx: int, agents_per_species: List[int]) -> int:
    """Map flat agent index to species index."""
    cumsum = 0
    for sp, count in enumerate(agents_per_species):
        if agent_idx < cumsum + count:
            return sp
        cumsum += count
    raise ValueError(f"agent_idx {agent_idx} out of range")


def compute_total_distance(assignment: Dict[int, List[int]], instance: dict) -> float:
    """Compute total shortest topology distance from an assignment."""
    dist_matrix = instance["topo_dist_matrix"]
    depot_nodes = instance["depot_topo_nodes"]
    task_nodes = instance["task_topo_nodes"]
    agents_per_species = instance["agents_per_species"]

    # Build agent -> depot mapping
    agent_depot = []
    for sp, count in enumerate(agents_per_species):
        for _ in range(count):
            agent_depot.append(depot_nodes[sp])

    total = 0.0
    for agent_idx, task_list in assignment.items():
        agent_idx = int(agent_idx)
        current_node = agent_depot[agent_idx]
        for task_idx in task_list:
            t_node = task_nodes[task_idx]
            d = dist_matrix[current_node][t_node]
            if d < float("inf"):
                total += d
            current_node = t_node
    return total


def greedy_solve_with_metrics(instance: dict) -> dict:
    """Run greedy and return makespan, success, distance, assignment."""
    n_tasks = instance["n_tasks"]
    n_species = instance["n_species"]
    topo_dist = instance["topo_dist_matrix"]
    task_nodes = instance["task_topo_nodes"]
    depot_nodes = instance["depot_topo_nodes"]
    task_types = instance["task_types"]
    capabilities = instance["species_capabilities"]
    agents_per_species = instance["agents_per_species"]
    exec_times = instance["task_exec_times"]
    task_requirements = instance.get("task_requirements", None)
    max_time = instance.get("max_time", 200.0)

    n_agents = sum(agents_per_species)

    # Agent state
    agent_current_node = []
    agent_available_time = []
    for sp in range(n_species):
        for _ in range(agents_per_species[sp]):
            agent_current_node.append(depot_nodes[sp])
            agent_available_time.append(0.0)

    task_assigned = [False] * n_tasks
    assignment = {a: [] for a in range(n_agents)}
    # per-task completion time (latest contributing robot)
    task_finish_time = [0.0] * n_tasks

    # For coalition tasks, track which capabilities are covered
    task_members = {t: [] for t in range(n_tasks)}

    while True:
        # Find earliest available agent
        best_agent = -1
        best_time = float("inf")
        for a in range(n_agents):
            if agent_available_time[a] < best_time:
                best_time = agent_available_time[a]
                best_agent = a

        if best_time == float("inf") or best_time > max_time:
            break

        sp = get_agent_species(best_agent, agents_per_species)
        current_node = agent_current_node[best_agent]

        # Find nearest compatible unassigned task
        best_task = -1
        best_dist = float("inf")
        for t in range(n_tasks):
            if task_assigned[t]:
                continue
            # Check if agent can contribute to this task
            if task_requirements is not None:
                req = task_requirements[t]
                # Check if this species has a needed capability not yet covered
                can_contribute = False
                covered_caps = set()
                for mem_agent in task_members[t]:
                    mem_sp = get_agent_species(mem_agent, agents_per_species)
                    for k in range(len(capabilities[mem_sp])):
                        if capabilities[mem_sp][k] and req[k] > 0:
                            covered_caps.add(k)
                for k in range(len(capabilities[sp])):
                    if capabilities[sp][k] and req[k] > 0 and k not in covered_caps:
                        can_contribute = True
                        break
                if not can_contribute:
                    continue
            else:
                if not capabilities[sp][task_types[t]]:
                    continue

            d = topo_dist[current_node][task_nodes[t]]
            if d < best_dist:
                best_dist = d
                best_task = t

        if best_task == -1:
            agent_available_time[best_agent] = float("inf")
            if all(t == float("inf") for t in agent_available_time):
                break
            continue

        # Assign agent to task
        task_members[best_task].append(best_agent)
        assignment[best_agent].append(best_task)

        # Check if task is fully covered
        if task_requirements is not None:
            req = task_requirements[best_task]
            covered_caps = set()
            for mem_agent in task_members[best_task]:
                mem_sp = get_agent_species(mem_agent, agents_per_species)
                for k in range(len(capabilities[mem_sp])):
                    if capabilities[mem_sp][k] and req[k] > 0:
                        covered_caps.add(k)
            needed = set(k for k in range(len(req)) if req[k] > 0)
            if covered_caps >= needed:
                task_assigned[best_task] = True
        else:
            task_assigned[best_task] = True

        travel_time = best_dist
        finish_time = best_time + travel_time + exec_times[best_task]
        agent_available_time[best_agent] = finish_time
        agent_current_node[best_agent] = task_nodes[best_task]
        # Track when this task becomes (or stays) complete: a coalition task's
        # finish time is the latest contributing agent's finish.
        task_finish_time[best_task] = max(task_finish_time[best_task], finish_time)

    # Compute metrics
    n_finished = sum(task_assigned)
    success_rate = n_finished / n_tasks
    # makespan: latest completion among completed tasks
    completed_finish = [task_finish_time[t] for t in range(n_tasks) if task_assigned[t]]
    makespan = max(completed_finish) if completed_finish else 0.0
    total_distance = compute_total_distance(assignment, instance)

    return {
        "makespan": makespan,
        "success_rate": success_rate,
        "n_completed": n_finished,
        "total_distance": total_distance,
        "assignment": assignment,
    }
