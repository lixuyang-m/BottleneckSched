"""Evaluation of policies and baselines on fixed instance sets.

Metrics per instance: makespan MS = T_sch if every task is finished, else
T_max; and whether every task was finished (task completion, TCR over a set).
"""

from __future__ import annotations

from typing import List, Optional

import torch

# Training support of the policies: entity slots and robot-count normaliser.
TRAIN_MAX_TASKS, TRAIN_MAX_AGENTS, TRAIN_MAX_SPECIES = 50, 25, 5
RL_MAX_STEPS = 300
BASELINE_MAX_STEPS = 2000


def size_patches(instances: List[dict]):
    """Environment / model patches and a step-budget scale for a group of instances.

    Inside the training support nothing changes.  Beyond it the entity slots
    are enlarged, the robot-count features keep the training normaliser, and
    step budgets grow with the task count.
    """
    nt = max(int(i["n_tasks"]) for i in instances)
    na = max(int(sum(i["agents_per_species"])) for i in instances)
    ns = max(int(i["n_species"]) for i in instances)
    if ns > TRAIN_MAX_SPECIES:
        raise ValueError(f"{ns} species exceeds the model's {TRAIN_MAX_SPECIES}")
    if nt <= TRAIN_MAX_TASKS and na <= TRAIN_MAX_AGENTS:
        return {"max_agents": TRAIN_MAX_AGENTS}, None, 1.0
    mt, ma = max(nt, TRAIN_MAX_TASKS), max(na, TRAIN_MAX_AGENTS)
    # The action space has mt + 1 entries and its size must stay odd: VMAS maps
    # discrete action 0 to u = 0 only for an odd number of actions, which is the
    # encoding the environment's _u_to_discrete inverts.
    if mt % 2:
        mt += 1
    env = {"max_tasks": mt, "max_agents": ma, "max_species": TRAIN_MAX_SPECIES, "count_norm": TRAIN_MAX_AGENTS}
    model = {"max_tasks": mt, "max_agents": ma, "max_graph_nodes": mt + TRAIN_MAX_SPECIES + ma,
             "agent_node_start": mt + TRAIN_MAX_SPECIES}
    return env, model, mt / TRAIN_MAX_TASKS


def scenario_of(env):
    base = env
    while hasattr(base, "base_env"):
        base = base.base_env
    return base.scenario


def episode_metrics(scen, idx: int) -> dict:
    nt = int(scen.n_tasks[idx].item())
    n_done = int(scen.task_finished[idx, :nt].sum().item())
    makespan = (min(float(scen.current_time[idx].item()), scen.max_time) if n_done == nt else scen.max_time)
    return {"makespan": makespan, "success_rate": n_done / max(nt, 1)}


def evaluate_policy(checkpoint: str, instances: List[dict], gate_on: bool = True,
                    device: str = "cpu", extract=None) -> List[dict]:
    """Greedy (mode) rollout of a policy checkpoint, one parallel env per instance.

    ``extract(scenario, env_index)`` may return extra entries for each row."""
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from bsched.checkpoint import build_experiment, close_experiment

    env_patch, model_patch, step_scale = size_patches(instances)
    max_steps = int(RL_MAX_STEPS * step_scale)
    env_patch = {"makespan_ref": "tmax", "gate_mix": False, "enable_gate_queue": gate_on, **env_patch}
    experiment = build_experiment(checkpoint, device=device, n_envs=len(instances), max_steps=max_steps,
                                  env_patch=env_patch, model_patch=model_patch)
    try:
        scen = scenario_of(experiment.test_env)
        scen.eval_mode = True
        scen.eval_instances = list(instances)
        scen.eval_cursor = 0
        with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
            td = experiment.test_env.reset()
            for _ in range(max_steps):
                if bool(scen.episode_done.all().item()):
                    break
                td = experiment.policy(td)
                td = experiment.test_env.step(td)["next"]
        return [dict(episode_metrics(scen, i), **(extract(scen, i) if extract else {}))
                for i in range(len(instances))]
    finally:
        close_experiment(experiment)


def run_assignment(assignment, instance: dict, gate_on: bool = True, strict: bool = True,
                   max_steps: Optional[int] = None, extract=None) -> dict:
    """Execute a baseline's task sequences in the environment (see bsched.baselines.replay)."""
    from bsched.baselines.replay import replay_assignment

    env_patch, _, step_scale = size_patches([instance])
    return replay_assignment(assignment, instance, strict=strict, gate_on=gate_on, env_patch=env_patch,
                             max_steps=max_steps or int(BASELINE_MAX_STEPS * step_scale), extract=extract)
