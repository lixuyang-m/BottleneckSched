"""Execute a baseline's task sequences in the environment.

A baseline produces, for every robot, an ordered list of tasks.  The plan is
executed with the same event-driven simulation, passage contention and metrics
as the learned policies: whenever a robot becomes idle it is dispatched to the
next task of its list.

* strict (AVNR, CTAS-D): planned tasks that are already finished, fully staffed
  or otherwise not available are skipped; when the list is exhausted the robot
  returns to its depot.  No task outside the plan is executed.
* non-strict (Greedy): when the list is exhausted, the robot takes the nearest
  available task, as the greedy rule does online.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch


def _nearest_task_action(scen, agent_idx: int, task_actions: List[int]) -> int:
    cur_node = int(scen.agent_topo_node[0, agent_idx].item())
    dist = scen.topo_dist_matrix[0]
    best_act, best_d = task_actions[0], float("inf")
    for act in task_actions:
        d = float(dist[cur_node, int(scen.task_topo_node[0, act - 1].item())].item())
        if d < best_d:
            best_d, best_act = d, act
    return best_act


def replay_assignment(assignment: Dict[int, List[int]], instance: dict, strict: bool = True,
                      gate_on: bool = True, env_patch: Optional[dict] = None, max_steps: int = 2000,
                      device: str = "cpu", extract=None) -> dict:
    """Run the plan {robot: [task, ...]}; returns makespan and success_rate
    (plus ``extract(scenario, 0)`` if given)."""
    from torchrl.envs.libs.vmas import VmasEnv
    from bsched.env.scheduling_env import BottleneckSchedulingEnv
    from bsched.evaluate import episode_metrics, scenario_of

    n_agents = sum(instance["agents_per_species"])
    env = VmasEnv(scenario=BottleneckSchedulingEnv(), num_envs=1, continuous_actions=False,
                  max_steps=max_steps, device=device, max_time=float(instance.get("max_time", 200.0)),
                  enable_gate_queue=gate_on, gate_mix=False, makespan_ref="tmax", **(env_patch or {}))
    scen = scenario_of(env)
    scen.eval_mode = True
    scen.eval_instances = [instance]
    scen.eval_cursor = 0
    td = env.reset()
    queues = {a: list(assignment.get(a, assignment.get(str(a), []))) for a in range(n_agents)}

    for _ in range(max_steps):
        if bool(scen.episode_done[0]):
            break
        mask = td["agents", "info", "action_mask"][0]
        valid = (mask[0] if mask.dim() > 1 else mask).nonzero().flatten().tolist()
        valid_set = set(valid)
        robot = int(scen.active_agent_idx[0].item())
        queue = queues.get(robot, [])
        action = None
        while queue:                       # next planned task that is still open
            task = queue.pop(0)
            if task + 1 in valid_set:
                action = task + 1
                break
        if action is None:
            task_actions = [v for v in valid if v != 0]
            action = _nearest_task_action(scen, robot, task_actions) if (task_actions and not strict) else 0
        td["agents", "action"] = torch.tensor([[action]], dtype=torch.long, device=device)
        td = env.step(td)["next"]

    out = episode_metrics(scen, 0)
    if extract is not None:
        out.update(extract(scen, 0))
    env.close()
    return out
