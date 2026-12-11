"""Problem instances: export, generation and round-trip checks.

Test instances are produced by the environment's own random reset (the training
distribution) with a fixed size and seed and exported to an instance dict.  The
same dict is used by the baselines and, via ``scenario.eval_instances``, by the
RL evaluation.  ``check_round_trip`` verifies that an environment reset from the
exported dict reproduces the generated state exactly.

Seed ranges: validation 800000 + i, test 900000 + i.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

import torch

from bsched.env.topology import TopologySpec
from bsched.env.traffic import GateSimulatorConfig, TopologyRouter

VALIDATION_SEED = 800000
TEST_SEED = 900000


def compute_static_dist_matrix(topology_spec_dict: dict, velocity: float = 0.2) -> List[List[float]]:
    """All-pairs static travel times [src][dst] (sum of edge length / velocity)."""
    spec = TopologySpec.from_dict(topology_spec_dict)
    router = TopologyRouter(spec, GateSimulatorConfig(velocity=velocity))
    node_ids = sorted(n.node_id for n in spec.nodes)
    size = max(node_ids) + 1
    dist = [[float("inf")] * size for _ in range(size)]
    for nid in node_ids:
        dist[nid][nid] = 0.0
    for src in node_ids:
        for dst in node_ids:
            if src == dst:
                continue
            try:
                dist[src][dst] = router.shortest_path(src, dst).static_cost
            except ValueError:  # unreachable
                pass
    return dist


def _scenario(env):
    base = env
    while hasattr(base, "base_env"):
        base = base.base_env
    return base.scenario


def export_instance(scen, idx: int) -> dict:
    """Instance dict (baseline format) of env `idx` right after a reset."""
    nt = int(scen.n_tasks[idx])
    n_sp = int(scen.n_species[idx])
    spec_dict = scen.topology_specs[idx].to_dict()
    return {
        "topology_spec": spec_dict,
        "n_tasks": nt,
        "n_species": n_sp,
        "agents_per_species": [int(v) for v in scen.species_n_agents[idx, :n_sp].tolist()],
        "species_capabilities": [[bool(v) for v in row] for row in
                                 scen.species_capability[idx, :n_sp].tolist()],
        "depot_topo_nodes": [int(v) for v in scen.depot_topo_node[idx, :n_sp].tolist()],
        "task_types": [int(v) for v in scen.task_type[idx, :nt].tolist()],
        "task_topo_nodes": [int(v) for v in scen.task_topo_node[idx, :nt].tolist()],
        "task_exec_times": [float(v) for v in scen.task_exec_times[idx, :nt].tolist()],
        "task_requirements": [[float(v) for v in row] for row in
                              scen.task_requirements[idx, :nt].tolist()],
        "topo_dist_matrix": compute_static_dist_matrix(spec_dict),
        "max_time": float(scen.max_time),
    }


# state compared by check_round_trip: (name, slicer over [idx])
_STATE = (
    "n_tasks", "n_species", "n_agents", "species_capability", "species_n_agents",
    "agent_capability", "agent_species_id", "agent_topo_node", "depot_topo_node",
    "task_topo_node", "task_type", "task_exec_times", "task_requirements",
    "topo_dist_matrix",
)


def snapshot(scen, idx: int) -> Dict[str, torch.Tensor]:
    out = {name: getattr(scen, name)[idx].clone() for name in _STATE}
    sim = scen.gate_simulators[idx]
    out["bottlenecks"] = sorted(sim.bottleneck_edges) if sim is not None else []
    return out


def _seeded_reset(env, scen, seed: int) -> None:
    """env.reset() with the generator seeded at the moment it samples.

    torchrl/VMAS touch the Python RNG inside reset() before the environment's
    _reset_random runs, so seeding before env.reset() is not enough.  The
    topology generator draws from random.Random(topology_seed + env index), or
    from OS entropy when topology_seed is None, so it is pinned as well.
    """
    original = scen._reset_random

    def seeded(idx, _orig=original):
        scen.topology_seed = seed
        random.seed(seed)
        torch.manual_seed(seed)
        return _orig(idx)

    scen._reset_random = seeded
    try:
        env.reset()
    finally:
        scen._reset_random = original
        scen.topology_seed = None


def generate_instances(env_factory, sizes: List[Tuple[int, int, int]], seeds: List[int],
                       check: bool = True) -> List[dict]:
    """One instance per (size, seed) from the training generator.

    env_factory(n_tasks, n_species, per_species) -> VmasEnv with num_envs=1
    whose ranges are pinned to that size.  The Python RNG and the topology seed
    are set to the instance seed right before the reset, so an instance is a
    function of (generator config, size, seed) only (see check_reproducible).
    """
    out = []
    for (nt, ns, per), seed in zip(sizes, seeds):
        env = env_factory(nt, ns, per)
        scen = _scenario(env)
        _seeded_reset(env, scen, seed)
        inst = export_instance(scen, 0)
        inst["seed"] = seed
        if check:
            check_round_trip(env, inst)
        out.append(inst)
    return out


def check_round_trip(env, inst: dict) -> None:
    """Reset `env` from `inst` and assert the state equals the generated one."""
    scen = _scenario(env)
    before = snapshot(scen, 0)
    scen.eval_mode = True
    scen.eval_instances = [inst]
    scen.eval_cursor = 0
    env.reset()
    after = snapshot(scen, 0)
    scen.eval_mode = False
    for name, a in before.items():
        b = after[name]
        same = (a == b) if not torch.is_tensor(a) else (
            a.shape == b.shape and bool(torch.equal(torch.nan_to_num(a.float(), posinf=1e30),
                                                     torch.nan_to_num(b.float(), posinf=1e30))))
        if not same:
            raise AssertionError(f"round trip mismatch in {name} (seed {inst.get('seed')})")


def _strip(inst: dict) -> dict:
    return {k: v for k, v in inst.items() if k != "seed"}


def check_reproducible(env_factory, size: Tuple[int, int, int], seed: int) -> None:
    """Generating the same (size, seed) twice must give identical instances."""
    a = generate_instances(env_factory, [size], [seed], check=False)[0]
    b = generate_instances(env_factory, [size], [seed], check=False)[0]
    if _strip(a) != _strip(b):
        diff = [k for k in a if a[k] != b.get(k)]
        raise AssertionError(f"instance generation not reproducible for {size} seed {seed}: {diff}")
