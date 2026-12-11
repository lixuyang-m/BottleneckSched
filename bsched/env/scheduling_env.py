"""Event-driven scheduling environment on bottlenecked topological graphs.

The environment is a VMAS scenario with a single "scheduler" agent.  An episode
is one instance: robots of several species (robot types sharing a capability
vector and a depot) and tasks with capability requirements, placed on the nodes
of a topological graph whose bottleneck edges are single-lane passages.

Decisions are taken whenever a robot becomes idle.  The scheduler dispatches
the active robot either to a task it can contribute to or back to its depot
(action 0).  Between decisions the simulation advances to the next robot
arrival or task completion.  Robots travel along shortest routes; a passage
admits only one direction at a time, and robots waiting for the opposite
direction to clear are queued by the traffic simulator.  A task starts when
the robots assigned to it jointly cover its requirements (a coalition) and the
last member has arrived; robots that arrive earlier wait at the task.

Observation (flat vector per environment):
    node features   MAX_GRAPH_NODES x NODE_FEAT_DIM   tasks | depots | robots
    distance matrix MAX_GRAPH_NODES x MAX_GRAPH_NODES normalised shortest-path
                                                      distances between nodes
    active robot    MAX_AGENTS                        one-hot indicator
    decision flag   1                                 always 1 (task selection)
    topology        TOPOLOGY_SUMMARY_DIM              template, rooms, passages
                                                      and per-passage direction,
                                                      time until free and validity

Reward: each transition is charged the elapsed time, so that the undiscounted
return is -T_sch / T_ref when every task is finished and -T_max / T_ref
otherwise, plus a potential-based shaping term on the fraction of finished
tasks.
"""

from __future__ import annotations

import copy
import dataclasses
import heapq
import math
import random
from typing import List, Optional

import torch
from vmas.simulator.core import Agent, Sphere, World
from vmas.simulator.dynamics.static import Static
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color

from bsched.env.topology import TopologySpec
from bsched.env.topology_generator import TopologyGeneratorConfig, generate_topology_spec
from bsched.env.traffic import GateSimulatorConfig, TrafficSimulator


class BottleneckSchedulingEnv(BaseScenario):
    """VMAS scenario of the bottleneck-aware scheduling problem."""

    # Entity slots of the training setting (enlarged for larger evaluations).
    MAX_AGENTS = 25
    MAX_TASKS = 50
    MAX_SPECIES = 5
    AGENT_NODE_START = MAX_TASKS + MAX_SPECIES
    MAX_GRAPH_NODES = MAX_TASKS + MAX_SPECIES + MAX_AGENTS
    N_TASK_TYPES = 5                      # capability types
    ACTION_DIM = MAX_TASKS + 1            # 0 = return to depot, 1..MAX_TASKS = task
    MAX_REQUIREMENT = 2                   # task requirements per type are in {0, 1}
    # Node features: status(K) | requirement(K) | 12 scalar slots (see _build_node_features)
    NODE_FEAT_DIM = 2 * N_TASK_TYPES + 12
    N_PASSAGE_SLOTS = 18
    TOPOLOGY_SUMMARY_DIM = 8 + 3 * N_PASSAGE_SLOTS
    OBS_DIM = (MAX_GRAPH_NODES * NODE_FEAT_DIM + MAX_GRAPH_NODES * MAX_GRAPH_NODES
               + MAX_AGENTS + 1 + TOPOLOGY_SUMMARY_DIM)

    # ------------------------------------------------------------------ setup
    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        cls = type(self)
        self.MAX_TASKS = kwargs.get("max_tasks", cls.MAX_TASKS)
        self.MAX_AGENTS = kwargs.get("max_agents", cls.MAX_AGENTS)
        self.MAX_SPECIES = kwargs.get("max_species", cls.MAX_SPECIES)
        self.AGENT_NODE_START = self.MAX_TASKS + self.MAX_SPECIES
        self.MAX_GRAPH_NODES = self.MAX_TASKS + self.MAX_SPECIES + self.MAX_AGENTS
        self.ACTION_DIM = self.MAX_TASKS + 1
        self.OBS_DIM = (self.MAX_GRAPH_NODES * self.NODE_FEAT_DIM
                        + self.MAX_GRAPH_NODES * self.MAX_GRAPH_NODES
                        + self.MAX_AGENTS + 1 + self.TOPOLOGY_SUMMARY_DIM)
        self._max_topo_nodes = self.MAX_GRAPH_NODES + 20
        # Normaliser of robot-count features; evaluations with enlarged entity
        # slots keep the training value so that these features keep their scale.
        self.count_norm = kwargs.get("count_norm", None)

        # Instance distribution of random resets (training).
        self.max_time = float(kwargs.get("max_time", 200.0))
        self.task_exec_time_range = tuple(kwargs.get("task_exec_time_range", (1.0, 5.0)))
        self.tasks_range = tuple(kwargs.get("tasks_range", (15, 50)))
        self.species_range = tuple(kwargs.get("species_range", (3, 5)))
        self.agents_per_species_range = tuple(kwargs.get("agents_per_species_range", (2, 5)))
        self.topology_templates = tuple(kwargs.get("topology_templates", ("cross",)))
        self.topology_seed = kwargs.get("topology_seed", None)
        self._topology_gen_config = TopologyGeneratorConfig(
            map_size=36.0, gate_width=2.2, gate_length=1.4, approach_distance=2.0,
            room_edge_scale=1.0 / 6.0, seed=self.topology_seed,
        )

        # Passage contention.  With gate_mix, every reset draws contention ON
        # with probability gate_mix_ratio (training); otherwise enable_gate_queue
        # applies to all environments (evaluation).
        self.enable_gate_queue = bool(kwargs.get("enable_gate_queue", True))
        self.gate_mix = bool(kwargs.get("gate_mix", False))
        self.gate_mix_ratio = float(kwargs.get("gate_mix_ratio", 0.5))
        self._gate_sim_config = GateSimulatorConfig(velocity=0.2,
                                                    enable_gate_queue=self.enable_gate_queue)
        self._gate_cfg_on = dataclasses.replace(self._gate_sim_config, enable_gate_queue=True)
        self._gate_cfg_off = dataclasses.replace(self._gate_sim_config, enable_gate_queue=False)

        # Reward: elapsed time normalised by T_ref ("greedy": the makespan of the
        # greedy baseline on the instance; "tmax": T_max), plus potential-based
        # shaping on the finished-task fraction.
        self.makespan_ref = str(kwargs.get("makespan_ref", "greedy"))
        if self.makespan_ref not in ("tmax", "greedy"):
            raise ValueError(f"unknown makespan_ref {self.makespan_ref!r}")
        self.shaping_weight = float(kwargs.get("shaping_weight", 1.0))
        self.shaping_gamma = float(kwargs.get("shaping_gamma", 1.0))

        world = World(batch_dim=batch_dim, device=device, dt=0.1)
        world.add_agent(Agent(
            name="scheduler", shape=Sphere(radius=0.02), collide=False, color=Color.BLUE,
            discrete_action_nvec=[self.ACTION_DIM], dynamics=Static(),
        ))
        self._init_state_tensors(batch_dim, device)
        return world

    def _init_state_tensors(self, batch_dim: int, device: torch.device):
        B, T, A, S, K = batch_dim, self.MAX_TASKS, self.MAX_AGENTS, self.MAX_SPECIES, self.N_TASK_TYPES
        self.device = device
        self.batch_dim = B
        self._batch_range = torch.arange(B, device=device)

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(*shape, dtype=dtype, device=device)

        def full(shape, value, dtype=torch.float32):
            return torch.full(shape, value, dtype=dtype, device=device)

        # sizes
        self.n_agents = zeros(B, dtype=torch.long)
        self.n_tasks = zeros(B, dtype=torch.long)
        self.n_species = zeros(B, dtype=torch.long)
        self.n_graph_nodes = zeros(B, dtype=torch.long)
        self.n_topo_nodes = zeros(B, dtype=torch.long)
        # species and robots
        self.species_capability = zeros(B, S, K, dtype=torch.bool)
        self.species_n_agents = zeros(B, S, dtype=torch.long)
        self.depot_topo_node = zeros(B, S, dtype=torch.long)
        self.agent_species_id = zeros(B, A, dtype=torch.long)
        self.agent_capability = zeros(B, A, K, dtype=torch.bool)
        self.agent_active_mask = zeros(B, A, dtype=torch.bool)
        self.agent_idle = torch.ones(B, A, dtype=torch.bool, device=device)
        self.agent_current_target = full((B, A), -1, dtype=torch.long)
        self.agent_current_task = zeros(B, A, dtype=torch.long)
        self.agent_arrival_time = full((B, A), float("inf"))
        self.agent_next_decision = zeros(B, A)
        self.agent_last_arrival_time = zeros(B, A)
        self.agent_travel_dist = zeros(B, A)
        self.agent_topo_node = zeros(B, A, dtype=torch.long)
        self.agent_returned = zeros(B, A, dtype=torch.bool)
        self.agent_assigned = zeros(B, A, dtype=torch.bool)
        self.agent_no_choice = zeros(B, A, dtype=torch.bool)
        self.agent_total_gate_wait = zeros(B, A)
        # tasks
        self.task_type = zeros(B, T, dtype=torch.long)
        self.task_active_mask = zeros(B, T, dtype=torch.bool)
        self.task_finished = zeros(B, T, dtype=torch.bool)
        self.task_assigned_to = full((B, T), -1, dtype=torch.long)
        self.task_topo_node = zeros(B, T, dtype=torch.long)
        self.task_exec_times = zeros(B, T)
        self.task_requirements = zeros(B, T, K)
        self.task_status = zeros(B, T, K)          # requirement not yet covered
        self.task_is_coalition = zeros(B, T, dtype=torch.bool)
        self.task_feasible_assignment = zeros(B, T, dtype=torch.bool)   # coalition complete
        self.task_time_start = zeros(B, T)
        self.task_time_finish = zeros(B, T)
        self.task_members = zeros(B, T, A, dtype=torch.bool)
        self.task_member_arrival = full((B, T, A), float("inf"))
        self.task_abandoned_count = zeros(B, T, A)
        # distances
        self.topo_dist_matrix = zeros(B, self._max_topo_nodes, self._max_topo_nodes)
        self.graph_dist_matrix = zeros(B, self.MAX_GRAPH_NODES, self.MAX_GRAPH_NODES)
        self._robot_task_dist = zeros(B, A, T)
        # topology and passages
        self.topology_specs: List[Optional[TopologySpec]] = [None] * B
        self.gate_simulators: List[Optional[TrafficSimulator]] = [None] * B
        self.env_gate_on = full((B,), self.enable_gate_queue, dtype=torch.bool)
        self._traffic_la: List[Optional[object]] = [None] * B
        self.last_assignment_info: List[Optional[dict]] = [None] * B
        self.dispatch_log: List[List[dict]] = [[] for _ in range(B)]   # committed dispatches per episode
        self.traffic_stats = {"departure_fixups": 0, "passage_slot_overflow": 0}
        # decision process and reward
        self.current_time = zeros(B)
        self.active_agent_idx = zeros(B, dtype=torch.long)
        self.selection_mode = torch.ones(B, dtype=torch.long, device=device)
        self.episode_done = zeros(B, dtype=torch.bool)
        self.prev_potential = zeros(B)
        self.prev_reward_clock = zeros(B)
        self.reward_scale = full((B,), self.max_time)
        self._step_reward = zeros(B)
        self.assignment_history = [dict() for _ in range(B)]
        # evaluation instances (set by the evaluation code)
        self.eval_mode = False
        self.eval_instances = None
        self.eval_cursor = 0
        self._cached_action_mask = None
        self._cached_topo_summary = None

    # ------------------------------------------------------------------ reset
    def reset_world_at(self, env_index=None):
        indices = self._batch_range if env_index is None else self._normalize_env_indices(env_index)
        for idx in indices.detach().cpu().tolist():
            self._reset_single_env(idx)
        self._refresh_feature_caches(None if env_index is None else indices)

    def _reset_single_env(self, idx: int):
        if self.eval_mode and self.eval_instances is not None:
            self._reset_from_instance(idx)
        else:
            self._reset_random(idx)

        self.current_time[idx] = 0.0
        self.episode_done[idx] = False
        self.agent_idle[idx] = True
        self.agent_current_target[idx] = -1
        self.agent_arrival_time[idx] = float("inf")
        self.agent_travel_dist[idx] = 0.0
        self.agent_next_decision[idx] = 0.0
        self.agent_last_arrival_time[idx] = 0.0
        self.agent_returned[idx] = False
        self.agent_assigned[idx] = False
        self.agent_no_choice[idx] = False
        self.agent_current_task[idx] = -1
        for a in range(int(self.n_agents[idx].item())):
            self.agent_current_task[idx, a] = self._agent_depot_id(idx, a)
        self.task_finished[idx] = False
        self.task_assigned_to[idx] = -1
        self._step_reward[idx] = 0.0
        self.selection_mode[idx] = 1
        self.assignment_history[idx] = dict()
        self.dispatch_log[idx] = []

        self._reset_cooperative_runtime(idx)
        self._find_next_active_agent(idx)
        self.prev_potential[idx] = self._compute_potential_single(idx)

    def _reset_cooperative_runtime(self, idx: int):
        nt = int(self.n_tasks[idx].item())
        self.task_members[idx] = False
        self.task_member_arrival[idx] = float("inf")
        self.task_is_coalition[idx] = False
        self.task_feasible_assignment[idx] = False
        self.task_time_start[idx] = 0.0
        self.task_time_finish[idx] = 0.0
        self.task_abandoned_count[idx] = 0.0
        self.task_status[idx] = 0.0
        self.task_active_mask[idx] = False
        if nt > 0:
            self.task_status[idx, :nt] = self.task_requirements[idx, :nt]
            self.task_is_coalition[idx, :nt] = self.task_requirements[idx, :nt].sum(dim=-1) > 1.0
            self.task_active_mask[idx, :nt] = True
            self.task_assigned_to[idx, :nt] = -1
        self.prev_reward_clock[idx] = 0.0
        if self.makespan_ref == "greedy":
            self.reward_scale[idx] = self._greedy_reference_makespan(idx)

    def _reset_random(self, idx: int):
        """Sample an instance from the training distribution."""
        species_caps = self._generate_species()
        n_sp = len(species_caps)
        agents_per_sp = []
        for _ in range(n_sp):
            agents_per_sp.append(self._randint(*self.agents_per_species_range))
        nt = min(self._randint(*self.tasks_range), self.MAX_TASKS)

        template = random.choice(list(self.topology_templates))
        spec_seed = None if self.topology_seed is None else self.topology_seed + idx
        spec = generate_topology_spec(template, config=self._topology_gen_config, seed=spec_seed)
        self._install_topology(idx, spec)
        self._set_sizes(idx, nt, n_sp, spec)

        task_nodes = self._sample_task_nodes(spec, nt)
        depot_nodes = self._sample_depot_nodes(spec, n_sp)
        self._set_entities(idx, nt, n_sp, agents_per_sp, species_caps, task_nodes, depot_nodes)

        a_idx = int(self.n_agents[idx].item())
        self.task_type[idx] = 0
        for t in range(nt):
            self.task_type[idx, t] = random.randint(0, self.N_TASK_TYPES - 1)
        for k in range(self.N_TASK_TYPES):
            has_task = (self.task_type[idx, :nt] == k).any()
            has_cap = self.agent_capability[idx, :a_idx, k].any()
            if has_task and not has_cap:
                # give capability k to a random species (all of its robots), so
                # that robots of one species stay homogeneous
                lucky = random.randint(0, a_idx - 1)
                sp = int(self.agent_species_id[idx, lucky].item())
                self.species_capability[idx, sp, k] = True
                same = self.agent_species_id[idx, :a_idx] == sp
                self.agent_capability[idx, :a_idx, k] |= same

        self.task_exec_times[idx] = 0
        lo, hi = self.task_exec_time_range
        for t in range(nt):
            self.task_exec_times[idx, t] = random.uniform(lo, hi)

        self._generate_task_requirements(idx, nt, a_idx)
        self._build_graph_dist_matrix(idx)
        self._build_robot_task_dist(idx)

    def _reset_from_instance(self, idx: int):
        """Load the next evaluation instance (instance dict, see bsched.env.instances)."""
        inst = self._pad_instance(self.eval_instances[self.eval_cursor % len(self.eval_instances)])
        self.eval_cursor += 1
        spec = TopologySpec.from_dict(inst["topology_spec"])
        self._install_topology(idx, spec)
        nt, n_sp = int(inst["n_tasks"]), int(inst["n_species"])
        self._set_sizes(idx, nt, n_sp, spec)
        self._set_entities(idx, nt, n_sp, [int(v) for v in inst["agents_per_species"]],
                           inst["species_capabilities"], list(inst["task_topo_nodes"]),
                           list(inst["depot_topo_nodes"]))
        self.task_type[idx] = 0
        self.task_type[idx, :nt] = torch.tensor(list(inst["task_types"]), device=self.device,
                                                dtype=torch.long)
        self.task_exec_times[idx] = 0
        self.task_exec_times[idx, :nt] = torch.tensor(inst["task_exec_times"], device=self.device,
                                                      dtype=torch.float32)
        self.task_assigned_to[idx] = -1
        self.task_finished[idx] = False
        self.agent_current_target[idx] = -1
        self.agent_arrival_time[idx] = float("inf")
        self.agent_travel_dist[idx] = 0.0

        reqs = inst["task_requirements"]
        self.task_requirements[idx] = 0.0
        for t in range(nt):
            for k in range(self.N_TASK_TYPES):
                self.task_requirements[idx, t, k] = float(reqs[t][k])
        self.task_status[idx] = 0.0
        self.task_status[idx, :nt] = self.task_requirements[idx, :nt]
        self.task_is_coalition[idx] = False
        self.task_is_coalition[idx, :nt] = self.task_requirements[idx, :nt].sum(dim=-1) > 1.0

        self._build_graph_dist_matrix(idx)
        self._build_robot_task_dist(idx)

    def _install_topology(self, idx: int, spec: TopologySpec):
        self.topology_specs[idx] = spec
        self.gate_simulators[idx] = self._make_traffic_sim(spec, self._gate_config_for_env(idx))
        self._traffic_la[idx] = None
        self.last_assignment_info[idx] = None
        self.agent_total_gate_wait[idx] = 0.0

    def _set_sizes(self, idx: int, nt: int, n_sp: int, spec: TopologySpec):
        n_topo = spec.n_nodes
        if n_topo > self.topo_dist_matrix.shape[1]:
            raise ValueError(f"topology has {n_topo} nodes, the buffer holds "
                             f"{self.topo_dist_matrix.shape[1]}")
        self.n_species[idx] = n_sp
        self.n_tasks[idx] = nt
        self.n_graph_nodes[idx] = nt + n_sp
        self.n_topo_nodes[idx] = n_topo
        self.topo_dist_matrix[idx] = 0
        self.topo_dist_matrix[idx, :n_topo, :n_topo] = self._static_distance_matrix(spec).to(self.device)

    def _set_entities(self, idx, nt, n_sp, agents_per_sp, species_caps, task_nodes, depot_nodes):
        self.task_topo_node[idx] = 0
        self.task_topo_node[idx, :nt] = torch.tensor(task_nodes, device=self.device, dtype=torch.long)
        self.task_active_mask[idx] = False
        self.task_active_mask[idx, :nt] = True
        self.depot_topo_node[idx] = 0
        self.depot_topo_node[idx, :n_sp] = torch.tensor(depot_nodes, device=self.device,
                                                        dtype=torch.long)
        self.species_capability[idx] = False
        self.species_n_agents[idx] = 0
        for s in range(n_sp):
            for k in range(self.N_TASK_TYPES):
                self.species_capability[idx, s, k] = bool(species_caps[s][k])
            self.species_n_agents[idx, s] = int(agents_per_sp[s])

        self.agent_capability[idx] = False
        self.agent_active_mask[idx] = False
        self.agent_species_id[idx] = 0
        self.agent_topo_node[idx] = 0
        a_idx = 0
        for s in range(n_sp):
            for _ in range(min(int(agents_per_sp[s]), self.MAX_AGENTS - a_idx)):
                self.agent_capability[idx, a_idx] = self.species_capability[idx, s]
                self.agent_active_mask[idx, a_idx] = True
                self.agent_species_id[idx, a_idx] = s
                self.agent_topo_node[idx, a_idx] = depot_nodes[s]
                a_idx += 1
        self.n_agents[idx] = a_idx

    def _generate_species(self):
        n_species = min(random.randint(*self.species_range), self.MAX_SPECIES)
        species_caps, used, attempts = [], set(), 0
        while len(species_caps) < n_species and attempts < 1000:
            attempts += 1
            caps = tuple(bool(random.randint(0, 1)) for _ in range(self.N_TASK_TYPES))
            if not any(caps) or caps in used:
                continue
            used.add(caps)
            species_caps.append(list(caps))
        while len(species_caps) < n_species:
            cap = [False] * self.N_TASK_TYPES
            cap[len(species_caps) % self.N_TASK_TYPES] = True
            species_caps.append(cap)
        return species_caps

    def _generate_task_requirements(self, idx: int, nt: int, n_agents: int):
        """Random requirement vectors that the team can cover."""
        self.task_requirements[idx] = 0.0
        total_ability = self.agent_capability[idx, :n_agents].float().sum(dim=0)
        for t in range(nt):
            req = torch.zeros(self.N_TASK_TYPES, device=self.device)
            for _ in range(100):
                values = [random.randrange(0, self.MAX_REQUIREMENT) for _ in range(self.N_TASK_TYPES)]
                if sum(values) == 0:
                    continue
                cand = torch.tensor(values, dtype=torch.float32, device=self.device)
                if bool((cand <= total_ability).all().item()):
                    req = cand
                    break
            if req.sum().item() <= 0:
                req[int(self.task_type[idx, t].item())] = 1.0
            self.task_requirements[idx, t] = req
            positive = (req > 0).nonzero(as_tuple=True)[0]
            if positive.numel() > 0:
                self.task_type[idx, t] = int(positive[0].item())
        self.task_status[idx, :nt] = self.task_requirements[idx, :nt]
        self.task_is_coalition[idx, :nt] = self.task_requirements[idx, :nt].sum(dim=-1) > 1.0

    @staticmethod
    def _randint(lo: int, hi: int) -> int:
        return lo if hi <= lo else random.randint(lo, hi)

    def _sample_task_nodes(self, spec, n_tasks: int) -> List[int]:
        # cycle through the rooms so that tasks are spread over rooms and passages
        room_ids = sorted(spec.task_sampling_nodes.keys())
        nodes = []
        for i in range(n_tasks):
            nodes.append(random.choice(spec.task_sampling_nodes[room_ids[i % len(room_ids)]]))
        random.shuffle(nodes)
        return nodes

    @staticmethod
    def _sample_depot_nodes(spec, n_species: int) -> List[int]:
        # all depots share room 1
        room_id = 1 if 1 in spec.depot_sampling_nodes else sorted(spec.depot_sampling_nodes)[0]
        return [spec.depot_sampling_nodes[room_id][0] for _ in range(n_species)]

    def _pad_instance(self, inst: dict) -> dict:
        """Pad capability / requirement vectors of an instance to N_TASK_TYPES."""
        def pad(values, fill):
            out = [fill] * self.N_TASK_TYPES
            for k, value in enumerate(list(values)[: self.N_TASK_TYPES]):
                out[k] = value
            return out

        padded = copy.deepcopy(inst)
        padded["species_capabilities"] = [[bool(x) for x in pad(c, False)]
                                          for c in padded["species_capabilities"]]
        padded["task_requirements"] = [[float(x) for x in pad(r, 0.0)]
                                       for r in padded["task_requirements"]]
        task_types = []
        for old_type, req in zip(padded["task_types"], padded["task_requirements"]):
            positives = [i for i, value in enumerate(req) if value > 0]
            task_types.append(positives[0] if positives else min(int(old_type), self.N_TASK_TYPES - 1))
        padded["task_types"] = task_types
        return padded

    def _greedy_reference_makespan(self, idx: int) -> float:
        """Greedy-baseline makespan of env `idx` (reward normaliser T_ref, >= 1)."""
        from bsched.baselines.greedy import greedy_solve_with_metrics
        from bsched.env.instances import export_instance
        ms = float(greedy_solve_with_metrics(export_instance(self, idx))["makespan"])
        if not math.isfinite(ms) or ms <= 0.0:
            ms = self.max_time
        return max(1.0, min(ms, self.max_time))

    # ------------------------------------------------------------- distances
    def _static_distance_matrix(self, spec) -> torch.Tensor:
        """All-pairs shortest-path lengths, normalised by the largest one."""
        n = spec.n_nodes
        dist = torch.full((n, n), float("inf"), dtype=torch.float32)
        adj = spec.adjacency()
        for src in range(n):
            dist[src, src] = 0.0
            heap = [(0.0, src)]
            best = {src: 0.0}
            while heap:
                cur_d, node = heapq.heappop(heap)
                if cur_d > best.get(node, float("inf")):
                    continue
                for nxt, edge in adj.get(node, []):
                    nd = cur_d + edge.length
                    if nd < best.get(nxt, float("inf")):
                        best[nxt] = nd
                        heapq.heappush(heap, (nd, nxt))
            for dst, value in best.items():
                dist[src, dst] = value
        finite = dist[torch.isfinite(dist)]
        if finite.numel() > 0 and finite.max() > 0:
            dist = dist / finite.max()
        return dist

    def _build_graph_dist_matrix(self, idx: int):
        """Distances between graph nodes: tasks 0.., depots MAX_TASKS.., robots AGENT_NODE_START.."""
        nt = int(self.n_tasks[idx].item())
        n_sp = int(self.n_species[idx].item())
        na = int(self.n_agents[idx].item())
        self.graph_dist_matrix[idx] = -1.0
        n_graph = nt + n_sp + na
        graph_indices = torch.zeros(n_graph, dtype=torch.long, device=self.device)
        topo_indices = torch.zeros(n_graph, dtype=torch.long, device=self.device)
        graph_indices[:nt] = torch.arange(nt, device=self.device)
        topo_indices[:nt] = self.task_topo_node[idx, :nt]
        graph_indices[nt:nt + n_sp] = self.MAX_TASKS + torch.arange(n_sp, device=self.device)
        topo_indices[nt:nt + n_sp] = self.depot_topo_node[idx, :n_sp]
        graph_indices[nt + n_sp:] = self.AGENT_NODE_START + torch.arange(na, device=self.device)
        topo_indices[nt + n_sp:] = self.agent_topo_node[idx, :na]
        dists = self.topo_dist_matrix[idx][topo_indices][:, topo_indices]
        gi_row = graph_indices.unsqueeze(1).expand(-1, n_graph)
        gi_col = graph_indices.unsqueeze(0).expand(n_graph, -1)
        self.graph_dist_matrix[idx][gi_row, gi_col] = dists

    def _update_agent_distances(self, idx: int, agent_idx: int):
        """Refresh the distances of one robot node after it has moved."""
        na = int(self.n_agents[idx].item())
        nt = int(self.n_tasks[idx].item())
        n_sp = int(self.n_species[idx].item())
        gi = self.AGENT_NODE_START + agent_idx
        agent_topo = int(self.agent_topo_node[idx, agent_idx].item())
        d_tasks = self.topo_dist_matrix[idx, agent_topo, self.task_topo_node[idx, :nt]]
        self.graph_dist_matrix[idx, gi, :nt] = d_tasks
        self.graph_dist_matrix[idx, :nt, gi] = d_tasks
        self._robot_task_dist[idx, agent_idx, :nt] = d_tasks
        d_depots = self.topo_dist_matrix[idx, agent_topo, self.depot_topo_node[idx, :n_sp]]
        depot_gi = self.MAX_TASKS + torch.arange(n_sp, device=self.device)
        self.graph_dist_matrix[idx, gi, depot_gi] = d_depots
        self.graph_dist_matrix[idx, depot_gi, gi] = d_depots
        d_agents = self.topo_dist_matrix[idx, agent_topo, self.agent_topo_node[idx, :na]]
        agent_gis = self.AGENT_NODE_START + torch.arange(na, device=self.device)
        self.graph_dist_matrix[idx, gi, agent_gis] = d_agents
        self.graph_dist_matrix[idx, agent_gis, gi] = d_agents
        self.graph_dist_matrix[idx, gi, gi] = 0.0

    def _update_agent_distances_batch(self, agent_mask):
        for b in agent_mask.any(dim=1).nonzero(as_tuple=True)[0].tolist():
            for ai in agent_mask[b].nonzero(as_tuple=True)[0].tolist():
                self._update_agent_distances(b, ai)

    def _build_robot_task_dist(self, idx: int):
        na = int(self.n_agents[idx].item())
        nt = int(self.n_tasks[idx].item())
        self._robot_task_dist[idx] = 0
        if na > 0 and nt > 0:
            agent_topos = self.agent_topo_node[idx, :na]
            task_topos = self.task_topo_node[idx, :nt]
            self._robot_task_dist[idx, :na, :nt] = self.topo_dist_matrix[idx][agent_topos][:, task_topos]

    # ------------------------------------------------------ passages / traffic
    def _gate_config_for_env(self, idx: int) -> GateSimulatorConfig:
        if not self.gate_mix:
            self.env_gate_on[idx] = self.enable_gate_queue
            return self._gate_sim_config
        gate_on = bool(torch.rand(()).item() < self.gate_mix_ratio)
        self.env_gate_on[idx] = gate_on
        return self._gate_cfg_on if gate_on else self._gate_cfg_off

    def _make_traffic_sim(self, spec: TopologySpec, cfg: GateSimulatorConfig):
        sim = TrafficSimulator(spec, cfg)
        if len(sim.bottleneck_edges) > self.N_PASSAGE_SLOTS:
            self.traffic_stats["passage_slot_overflow"] += 1
        return sim

    def _sync_traffic(self, env_idx: int) -> None:
        """Advance the traffic simulation to the env clock; book realised waits."""
        sim = self.gate_simulators[env_idx]
        if sim is None:
            return
        sim.advance_to(float(self.current_time[env_idx].item()))
        for robot, wait in sim.pop_realized_waits().items():
            self.agent_total_gate_wait[env_idx, robot] += wait

    def _refresh_traffic(self, env_idx: int) -> None:
        """After a dispatch, refresh the predicted arrivals of all travelling robots.

        No robot joins the traffic between two dispatches, so the lookahead is
        exact until the next dispatch.  A task whose coalition is complete starts
        when its last member arrives.
        """
        sim = self.gate_simulators[env_idx]
        la = sim.lookahead()
        self._traffic_la[env_idx] = la
        for robot, wait in sim.pop_realized_waits().items():
            self.agent_total_gate_wait[env_idx, robot] += wait
        wait_limit = self.max_time
        for robot, arrival in la.arrivals.items():
            self.agent_last_arrival_time[env_idx, robot] = arrival
            task = int(self.agent_current_task[env_idx, robot].item())
            if task >= 0 and bool(self.task_members[env_idx, task, robot]):
                self.task_member_arrival[env_idx, task, robot] = arrival
                self.agent_arrival_time[env_idx, robot] = arrival + wait_limit
                self.agent_next_decision[env_idx, robot] = arrival + wait_limit
            elif task < 0:
                self.agent_arrival_time[env_idx, robot] = arrival
                self.agent_next_decision[env_idx, robot] = arrival
        nt = int(self.n_tasks[env_idx].item())
        staffed = (self.task_feasible_assignment[env_idx, :nt]
                   & ~self.task_finished[env_idx, :nt]).nonzero(as_tuple=True)[0].tolist()
        for task in staffed:
            members = self.task_members[env_idx, task].nonzero(as_tuple=True)[0]
            if members.numel() == 0:
                continue
            start = self.task_member_arrival[env_idx, task, members].max()
            finish = start + self.task_exec_times[env_idx, task]
            self.task_time_start[env_idx, task] = start
            self.task_time_finish[env_idx, task] = finish
            self.agent_arrival_time[env_idx, members] = finish
            self.agent_next_decision[env_idx, members] = finish

    def _effective_departure_time(self, env_idx: int, agent_idx: int) -> float:
        current = float(self.current_time[env_idx].item())
        prev_task = int(self.agent_current_task[env_idx, agent_idx].item())
        if prev_task >= 0 and float(self.task_time_finish[env_idx, prev_task].item()) < current:
            self.traffic_stats["departure_fixups"] += 1    # departures never lie in the past
        return current

    # --------------------------------------------------------------- dispatch
    def _execute_assignment(self, env_idx: int, agent_idx: int, task_idx: int):
        if self.task_feasible_assignment[env_idx, task_idx] or self.task_finished[env_idx, task_idx]:
            return
        start_node = int(self.agent_topo_node[env_idx, agent_idx].item())
        goal_node = int(self.task_topo_node[env_idx, task_idx].item())
        depart_time = self._effective_departure_time(env_idx, agent_idx)
        trip = self.gate_simulators[env_idx].dispatch(agent_idx, start_node, goal_node, depart_time)
        self.agent_idle[env_idx, agent_idx] = False
        self.agent_returned[env_idx, agent_idx] = False
        self.agent_no_choice[env_idx, agent_idx] = False
        self.agent_assigned[env_idx, agent_idx] = False
        self.agent_current_task[env_idx, agent_idx] = task_idx
        self.agent_current_target[env_idx, agent_idx] = task_idx
        self.agent_travel_dist[env_idx, agent_idx] += trip.route.static_cost
        self.task_assigned_to[env_idx, task_idx] = agent_idx
        self.assignment_history[env_idx].setdefault(agent_idx, []).append(task_idx)
        self.task_members[env_idx, task_idx, agent_idx] = True
        if trip.done:                                   # empty route: already there
            arrival = float(trip.arrival_time)
            self.agent_last_arrival_time[env_idx, agent_idx] = arrival
            self.task_member_arrival[env_idx, task_idx, agent_idx] = arrival
            self.agent_arrival_time[env_idx, agent_idx] = arrival + self.max_time
            self.agent_next_decision[env_idx, agent_idx] = self.agent_arrival_time[env_idx, agent_idx]
        self._refresh_traffic(env_idx)
        self._record_dispatch_info(env_idx, agent_idx, task_idx, start_node, goal_node, trip)
        self._task_update(env_idx)
        self._agent_update(env_idx)

    def _execute_depot_return(self, env_idx: int, agent_idx: int):
        start_node = int(self.agent_topo_node[env_idx, agent_idx].item())
        goal_node = self._agent_depot_node(env_idx, agent_idx)
        depart_time = self._effective_departure_time(env_idx, agent_idx)
        trip = self.gate_simulators[env_idx].dispatch(agent_idx, start_node, goal_node, depart_time)
        self.agent_idle[env_idx, agent_idx] = False
        self.agent_current_task[env_idx, agent_idx] = -1
        self.agent_current_target[env_idx, agent_idx] = self._agent_depot_id(env_idx, agent_idx)
        self.agent_no_choice[env_idx, agent_idx] = False
        self.agent_assigned[env_idx, agent_idx] = False
        self.agent_travel_dist[env_idx, agent_idx] += trip.route.static_cost
        if trip.done:
            arrival = float(trip.arrival_time)
            self.agent_last_arrival_time[env_idx, agent_idx] = arrival
            self.agent_arrival_time[env_idx, agent_idx] = arrival
            self.agent_next_decision[env_idx, agent_idx] = arrival
        self._refresh_traffic(env_idx)
        self._record_dispatch_info(env_idx, agent_idx, -1, start_node, goal_node, trip)
        self._task_update(env_idx)
        self._agent_update(env_idx)

    def _record_dispatch_info(self, env_idx, agent_idx, task_idx, start_node, goal_node, trip):
        la = self._traffic_la[env_idx]
        arrival = float(trip.arrival_time) if trip.done else float(la.arrivals[agent_idx])
        now = float(self.current_time[env_idx].item())
        info = {
            "agent": agent_idx,
            "task": task_idx,
            "start_node": start_node,
            "goal_node": goal_node,
            "route_nodes": list(trip.route.node_path),
            "gate_ids": list(trip.route.gate_ids),
            # predicted at dispatch time; realised passage events are in
            # gate_simulators[env].export_log()
            "travel_time": arrival - trip.depart_time,
            "gate_wait": float(la.pending_waits.get(agent_idx, 0.0)) if la is not None else 0.0,
            "arrival_time": arrival,
            "decision_time": now,
            "departure_time": now,
            "kind": "task_dispatch" if task_idx >= 0 else "depot_return",
        }
        self.last_assignment_info[env_idx] = info
        self.dispatch_log[env_idx].append(info)

    # ------------------------------------------------- single-env event loop
    # Used at reset; post_step uses the batched equivalents further below.
    def _find_next_active_agent(self, idx: int):
        for _ in range(self.MAX_AGENTS * 5 + self.MAX_TASKS * 2):
            if self.episode_done[idx]:
                return
            self._task_update(idx)
            self._agent_update(idx)
            self._check_done_single(idx)
            if self.episode_done[idx]:
                return
            if self._select_candidate_agent(idx, self._current_time_candidates(idx)):
                return

            (finished_agents, blocked_agents), next_time = self._next_decision(idx)
            self.current_time[idx] = float(next_time)
            self._task_update(idx)
            self._agent_update(idx)
            self._check_done_single(idx)
            if self.episode_done[idx]:
                return

            ordered = finished_agents + [a for a in blocked_agents if a not in finished_agents]
            candidates = []
            for agent_idx in ordered:
                if agent_idx >= int(self.n_agents[idx].item()) or self.agent_returned[idx, agent_idx]:
                    continue
                if (not self.agent_idle[idx, agent_idx]
                        and torch.isfinite(self.agent_arrival_time[idx, agent_idx])
                        and float(self.agent_arrival_time[idx, agent_idx].item())
                        > float(self.current_time[idx].item()) + 1e-6):
                    continue
                self.agent_idle[idx, agent_idx] = True
                self.agent_no_choice[idx, agent_idx] = False
                if self._agent_has_decision_action(idx, agent_idx):
                    candidates.append(agent_idx)
                elif not self._all_tasks_feasible(idx):
                    self.agent_no_choice[idx, agent_idx] = True
                    self.agent_next_decision[idx, agent_idx] = float("inf")
            if self._select_candidate_agent(idx, candidates):
                return
        self._check_done_single(idx)
        if not self.episode_done[idx]:
            self.episode_done[idx] = True

    def _select_candidate_agent(self, idx: int, candidates: List[int]) -> bool:
        if not candidates:
            return False
        self.selection_mode[idx] = 1
        self.active_agent_idx[idx] = candidates[0]
        return True

    def _current_time_candidates(self, idx: int) -> List[int]:
        current_time = float(self.current_time[idx].item())
        candidates = []
        for agent_idx in range(int(self.n_agents[idx].item())):
            if not self.agent_idle[idx, agent_idx] or self.agent_returned[idx, agent_idx]:
                continue
            last_arrival = float(self.agent_last_arrival_time[idx, agent_idx].item())
            if last_arrival <= current_time + 1e-6 and self._agent_has_decision_action(idx, agent_idx):
                candidates.append(agent_idx)
        return candidates

    def _check_done_single(self, idx):
        nt = int(self.n_tasks[idx].item())
        na = int(self.n_agents[idx].item())
        if float(self.current_time[idx].item()) >= self.max_time:
            self.episode_done[idx] = True
            return
        all_tasks_finished = nt == 0 or bool(self.task_finished[idx, :nt].all().item())
        all_agents_returned = na == 0 or bool(self.agent_returned[idx, :na].all().item())
        self.episode_done[idx] = bool(all_tasks_finished and all_agents_returned)

    def _task_update(self, idx: int):
        """Start tasks whose coalition is complete and finish tasks that are done.

        A robot waits at its task until the coalition is complete; members are
        only released if their wait would exceed the episode horizon T_max.
        """
        nt = int(self.n_tasks[idx].item())
        current_time = float(self.current_time[idx].item())
        wait_limit = self.max_time
        for task_idx in range(nt):
            if not self.task_feasible_assignment[idx, task_idx]:
                members_mask = self.task_members[idx, task_idx]
                if not members_mask.any():
                    self.task_status[idx, task_idx] = self.task_requirements[idx, task_idx]
                    self.task_assigned_to[idx, task_idx] = -1
                    continue
                member_indices = members_mask.nonzero(as_tuple=True)[0]
                provided = self.agent_capability[idx, member_indices].float().sum(dim=0)
                status = self.task_requirements[idx, task_idx] - provided
                self.task_status[idx, task_idx] = status
                arrivals = self.task_member_arrival[idx, task_idx, member_indices]
                max_arrival = float(arrivals.max().item())
                min_arrival = float(arrivals.min().item())
                if bool((status <= 0).all().item()):
                    if max_arrival - min_arrival <= wait_limit:
                        self._start_task(idx, task_idx, member_indices, max_arrival)
                    else:
                        stale = member_indices[arrivals <= max_arrival - wait_limit]
                        for member in stale.tolist():
                            self._abandon_task(idx, member, task_idx)
                else:
                    stale = []
                    for member in member_indices.tolist():
                        arrival = float(self.task_member_arrival[idx, task_idx, member].item())
                        if current_time - arrival >= wait_limit:
                            stale.append(member)
                        else:
                            self.agent_arrival_time[idx, member] = arrival + wait_limit
                            self.agent_next_decision[idx, member] = arrival + wait_limit
                    for member in stale:
                        self._abandon_task(idx, member, task_idx)
            elif current_time >= float(self.task_time_finish[idx, task_idx].item()):
                self._finish_task(idx, task_idx)
        self._update_returned_agents(idx)

    def _start_task(self, idx: int, task_idx: int, member_indices: torch.Tensor, start_time: float):
        if self.task_feasible_assignment[idx, task_idx]:
            return
        finish_time = start_time + float(self.task_exec_times[idx, task_idx].item())
        self.task_feasible_assignment[idx, task_idx] = True
        self.task_time_start[idx, task_idx] = start_time
        self.task_time_finish[idx, task_idx] = finish_time
        self.task_status[idx, task_idx] = (self.task_requirements[idx, task_idx]
                                           - self.agent_capability[idx, member_indices].float().sum(dim=0))
        for member in member_indices.tolist():
            self.agent_arrival_time[idx, member] = finish_time
            self.agent_next_decision[idx, member] = finish_time
            if float(self.current_time[idx].item()) >= start_time:
                self.agent_assigned[idx, member] = True

    def _finish_task(self, idx: int, task_idx: int):
        if self.task_finished[idx, task_idx]:
            return
        self.task_finished[idx, task_idx] = True
        self.task_assigned_to[idx, task_idx] = -1
        for member in self.task_members[idx, task_idx].nonzero(as_tuple=True)[0].tolist():
            self._release_agent_at_task(idx, member, task_idx)

    def _release_agent_at_task(self, idx: int, agent_idx: int, task_idx: int):
        self.agent_idle[idx, agent_idx] = True
        self.agent_current_target[idx, agent_idx] = -1
        self.agent_arrival_time[idx, agent_idx] = float("inf")
        self.agent_next_decision[idx, agent_idx] = float(self.current_time[idx].item())
        self.agent_topo_node[idx, agent_idx] = self.task_topo_node[idx, task_idx]
        self.agent_last_arrival_time[idx, agent_idx] = float(self.current_time[idx].item())
        self.agent_assigned[idx, agent_idx] = False
        self._update_agent_distances(idx, agent_idx)

    def _abandon_task(self, idx: int, agent_idx: int, task_idx: int):
        arrival = float(self.task_member_arrival[idx, task_idx, agent_idx].item())
        current_time = float(self.current_time[idx].item())
        release_time = max(current_time, arrival + self.max_time) if math.isfinite(arrival) else current_time
        self.task_members[idx, task_idx, agent_idx] = False
        self.task_member_arrival[idx, task_idx, agent_idx] = float("inf")
        self.task_abandoned_count[idx, task_idx, agent_idx] += 1.0
        self.agent_assigned[idx, agent_idx] = False
        if release_time > current_time + 1e-6:
            self.agent_idle[idx, agent_idx] = False
            self.agent_current_target[idx, agent_idx] = task_idx
            self.agent_arrival_time[idx, agent_idx] = release_time
            self.agent_next_decision[idx, agent_idx] = release_time
        else:
            self.agent_idle[idx, agent_idx] = True
            self.agent_current_target[idx, agent_idx] = -1
            self.agent_arrival_time[idx, agent_idx] = float("inf")
            self.agent_next_decision[idx, agent_idx] = current_time
            self.agent_topo_node[idx, agent_idx] = self.task_topo_node[idx, task_idx]
            self.agent_assigned[idx, agent_idx] = False
            self._update_agent_distances(idx, agent_idx)
        if not self.task_members[idx, task_idx].any():
            self.task_assigned_to[idx, task_idx] = -1

    def _update_returned_agents(self, idx: int):
        na = int(self.n_agents[idx].item())
        if na <= 0:
            return
        terminal_return_enabled = self._all_tasks_feasible(idx)
        current_time = float(self.current_time[idx].item())
        candidates = (~self.agent_returned[idx, :na]
                      & (self.agent_current_task[idx, :na] < 0)
                      & (self.agent_current_target[idx, :na] < 0)
                      & (self.agent_last_arrival_time[idx, :na] <= current_time + 1e-6))
        if not candidates.any():
            return
        candidate_indices = candidates.nonzero(as_tuple=True)[0]
        self.agent_idle[idx, candidate_indices] = True
        self.agent_current_target[idx, candidate_indices] = -1
        self.agent_arrival_time[idx, candidate_indices] = float("inf")
        for agent_idx in candidate_indices.tolist():
            self.agent_topo_node[idx, agent_idx] = self._agent_depot_node(idx, agent_idx)
            self._update_agent_distances(idx, agent_idx)
        if terminal_return_enabled:
            self.agent_returned[idx, candidate_indices] = True
            self.agent_next_decision[idx, candidate_indices] = float("nan")

    def _agent_update(self, idx: int):
        """Set every robot's next decision time."""
        current_time = float(self.current_time[idx].item())
        all_feasible = self._all_tasks_feasible(idx)
        for agent_idx in range(int(self.n_agents[idx].item())):
            if self.agent_returned[idx, agent_idx]:
                self.agent_next_decision[idx, agent_idx] = float("nan")
                continue
            current_task = int(self.agent_current_task[idx, agent_idx].item())
            if current_task < 0:
                if all_feasible:
                    if self.agent_idle[idx, agent_idx]:
                        self.agent_next_decision[idx, agent_idx] = current_time
                    else:
                        self.agent_next_decision[idx, agent_idx] = self.agent_arrival_time[idx, agent_idx]
                elif not torch.isnan(self.agent_next_decision[idx, agent_idx]):
                    self.agent_next_decision[idx, agent_idx] = float("inf")
                self.agent_assigned[idx, agent_idx] = False
                continue
            if (self.task_feasible_assignment[idx, current_task]
                    and self.task_members[idx, current_task, agent_idx]):
                finish_time = float(self.task_time_finish[idx, current_task].item())
                self.agent_next_decision[idx, agent_idx] = finish_time
                self.agent_arrival_time[idx, agent_idx] = finish_time
                if current_time >= float(self.task_time_start[idx, current_task].item()):
                    self.agent_assigned[idx, agent_idx] = True
            else:
                release = float(self.agent_last_arrival_time[idx, agent_idx].item()) + self.max_time
                self.agent_next_decision[idx, agent_idx] = release
                self.agent_arrival_time[idx, agent_idx] = release
                self.agent_assigned[idx, agent_idx] = False

    def _next_decision(self, idx: int):
        """Time of the next event and the robots released at it."""
        self._task_update(idx)
        self._agent_update(idx)
        na = int(self.n_agents[idx].item())
        effective_times = []
        for agent_idx in range(na):
            if self.agent_returned[idx, agent_idx]:
                effective_times.append(float("nan"))
                continue
            value = float(self.agent_next_decision[idx, agent_idx].item())
            effective_times.append(float("inf") if self.agent_no_choice[idx, agent_idx] else value)
        event_times = [t for t in effective_times if not math.isnan(t) and not math.isinf(t)]
        if event_times:
            next_time = min(event_times)
        else:
            arrivals = [float(self.agent_last_arrival_time[idx, a].item()) for a in range(na)]
            next_time = max(arrivals) if arrivals else float(self.current_time[idx].item())
        finished_agents = [a for a, t in enumerate(effective_times)
                           if not math.isnan(t) and not math.isinf(t) and abs(t - next_time) <= 1e-6]
        blocked_agents = [a for a, t in enumerate(effective_times)
                          if math.isinf(t)
                          and next_time >= float(self.agent_last_arrival_time[idx, a].item()) - 1e-6]
        return (finished_agents, blocked_agents), next_time

    # --------------------------------------------------- per-robot predicates
    def _all_tasks_feasible(self, idx: int) -> bool:
        nt = int(self.n_tasks[idx].item())
        return nt == 0 or bool(self.task_feasible_assignment[idx, :nt].all().item())

    def _agent_depot_node(self, idx: int, agent_idx: int) -> int:
        return int(self.depot_topo_node[idx, int(self.agent_species_id[idx, agent_idx].item())].item())

    def _agent_depot_id(self, idx: int, agent_idx: int) -> int:
        return -int(self.agent_species_id[idx, agent_idx].item()) - 1

    def _agent_can_contribute(self, idx: int, agent_idx: int, task_idx: int) -> bool:
        if not self.task_active_mask[idx, task_idx]:
            return False
        if self.task_finished[idx, task_idx] or self.task_feasible_assignment[idx, task_idx]:
            return False
        if self.task_members[idx, task_idx, agent_idx]:
            return False
        residual = self.task_status[idx, task_idx].clamp(min=0)
        if residual.sum().item() <= 0:
            residual = self.task_requirements[idx, task_idx].clamp(min=0)
        return torch.minimum(residual, self.agent_capability[idx, agent_idx].float()).sum().item() > 0

    def _agent_can_return(self, idx: int, agent_idx: int) -> bool:
        # an idle robot that has not returned may always go back to its depot
        return not self.agent_returned[idx, agent_idx] and bool(self.agent_idle[idx, agent_idx])

    def _agent_has_decision_action(self, idx: int, agent_idx: int) -> bool:
        if self.agent_returned[idx, agent_idx] or not self.agent_idle[idx, agent_idx]:
            return False
        nt = int(self.n_tasks[idx].item())
        has_task = any(self._agent_can_contribute(idx, agent_idx, t) for t in range(nt))
        return has_task or self._agent_can_return(idx, agent_idx)

    # ------------------------------------------------- batched event loop
    def _find_next_active_agent_batch(self):
        """Batched version of _find_next_active_agent over all environments."""
        device, B, A = self.device, self.batch_dim, self.MAX_AGENTS
        agent_range = torch.arange(A, device=device).unsqueeze(0)
        active = ~self.episode_done
        if not active.any():
            return
        for _ in range(self.MAX_AGENTS * 5 + self.MAX_TASKS * 2):
            if not active.any():
                return
            self._task_update_batch(active)
            self._agent_update_batch(active)
            self._check_done_batch(active)
            active = active & ~self.episode_done
            if not active.any():
                return

            # robots idle at the current time
            valid_agents = agent_range < self.n_agents.unsqueeze(1)
            at_current = self.agent_last_arrival_time <= self.current_time.unsqueeze(1) + 1e-6
            candidates = (self.agent_idle & ~self.agent_returned & valid_agents
                          & at_current & active.unsqueeze(1))
            candidates = candidates & self._agent_has_decision_action_batch()
            found = candidates.any(dim=1) & active
            if found.any():
                self._select_candidate_batch(candidates, found)
                active = active & ~found
                if not active.any():
                    return

            # advance to the next event
            next_times, finished_agents, blocked_agents = self._next_decision_batch(active)
            self.current_time = torch.where(active, next_times, self.current_time)
            self._task_update_batch(active)
            self._agent_update_batch(active)
            self._check_done_batch(active)
            active = active & ~self.episode_done
            if not active.any():
                return

            # release robots arriving now; finished robots take priority over blocked ones
            release_candidates = (finished_agents | blocked_agents) & active.unsqueeze(1)
            not_future = self.agent_idle | (torch.isfinite(self.agent_arrival_time)
                                            & (self.agent_arrival_time
                                               <= self.current_time.unsqueeze(1) + 1e-6))
            should_idle = release_candidates & (self.agent_idle | not_future)
            self.agent_idle = self.agent_idle | should_idle
            self.agent_no_choice = self.agent_no_choice & ~should_idle
            has_action = self._agent_has_decision_action_batch()
            new_candidates = should_idle & has_action & active.unsqueeze(1)
            no_action = should_idle & ~has_action & ~self._all_tasks_feasible_batch().unsqueeze(1)
            if no_action.any():
                self.agent_no_choice = self.agent_no_choice | no_action
                self.agent_next_decision = torch.where(
                    no_action, torch.tensor(float("inf"), device=device), self.agent_next_decision)
            if new_candidates.any():
                priority = torch.full((B, A), 999, device=device, dtype=torch.long)
                priority = torch.where(new_candidates & finished_agents, agent_range.expand(B, A), priority)
                priority = torch.where(new_candidates & blocked_agents & ~finished_agents,
                                       agent_range.expand(B, A) + A, priority)
                best_idx = priority.argmin(dim=1)
                found2 = new_candidates.any(dim=1) & active
                if found2.any():
                    selected = torch.zeros(B, A, dtype=torch.bool, device=device)
                    selected[torch.arange(B, device=device), best_idx] = True
                    selected = selected & new_candidates & found2.unsqueeze(1)
                    self._select_candidate_batch(selected, found2)
                    active = active & ~found2
        if active.any():
            self.episode_done = self.episode_done | active

    def _select_candidate_batch(self, candidates, found_mask):
        if not found_mask.any():
            return
        first_idx = candidates.float().argmax(dim=1)
        self.selection_mode = torch.where(found_mask, torch.tensor(1, device=self.device),
                                          self.selection_mode)
        self.active_agent_idx = torch.where(found_mask, first_idx, self.active_agent_idx)

    def _check_done_batch(self, active):
        task_range = torch.arange(self.MAX_TASKS, device=self.device).unsqueeze(0)
        agent_range = torch.arange(self.MAX_AGENTS, device=self.device).unsqueeze(0)
        all_finished = (self.task_finished | ~(task_range < self.n_tasks.unsqueeze(1))).all(dim=1)
        all_returned = (self.agent_returned | ~(agent_range < self.n_agents.unsqueeze(1))).all(dim=1)
        new_done = (all_finished & all_returned) | (self.current_time >= self.max_time)
        self.episode_done = self.episode_done | (active & new_done)

    def _task_update_batch(self, active):
        """Batched _task_update."""
        device = self.device
        valid_tasks = torch.arange(self.MAX_TASKS, device=device).unsqueeze(0) < self.n_tasks.unsqueeze(1)
        ct = self.current_time.unsqueeze(1)
        proc = active.unsqueeze(1) & valid_tasks
        wait_limit = self.max_time

        unfeasible = proc & ~self.task_feasible_assignment
        has_members = (self.task_members & unfeasible.unsqueeze(-1)).any(dim=-1)
        no_members = unfeasible & ~has_members
        if no_members.any():
            self.task_status = torch.where(no_members.unsqueeze(-1).expand_as(self.task_status),
                                           self.task_requirements, self.task_status)
            self.task_assigned_to = torch.where(no_members, torch.tensor(-1, device=device),
                                                self.task_assigned_to)

        active_unfeasible = unfeasible & has_members
        if active_unfeasible.any():
            member_sel = self.task_members & active_unfeasible.unsqueeze(-1)
            provided = torch.einsum("bta,bak->btk", member_sel.float(), self.agent_capability.float())
            new_status = self.task_requirements - provided
            self.task_status = torch.where(active_unfeasible.unsqueeze(-1).expand_as(self.task_status),
                                           new_status, self.task_status)
            max_arrival = torch.where(member_sel, self.task_member_arrival,
                                      torch.tensor(float("-inf"), device=device)).max(dim=-1).values
            min_arrival = torch.where(member_sel, self.task_member_arrival,
                                      torch.tensor(float("inf"), device=device)).min(dim=-1).values
            reqs_met = (new_status <= 0).all(dim=-1) & active_unfeasible
            wait_ok = (max_arrival - min_arrival) <= wait_limit
            can_start = reqs_met & wait_ok
            if can_start.any():
                self._start_task_batch(can_start, max_arrival)
            stale_window = reqs_met & ~wait_ok
            if stale_window.any():
                cutoff = (max_arrival - wait_limit).unsqueeze(-1)
                stale = (self.task_member_arrival <= cutoff) & self.task_members & stale_window.unsqueeze(-1)
                if stale.any():
                    self._abandon_members_batch(stale)

            reqs_not_met = active_unfeasible & ~reqs_met
            if reqs_not_met.any():
                member_arrivals = self.task_member_arrival
                waited_too_long = (ct.unsqueeze(-1) - member_arrivals) >= wait_limit
                timeout = waited_too_long & self.task_members & reqs_not_met.unsqueeze(-1)
                if timeout.any():
                    self._abandon_members_batch(timeout)
                waiting = ~waited_too_long & self.task_members & reqs_not_met.unsqueeze(-1)
                if waiting.any():
                    release_t = member_arrivals + wait_limit
                    release_per_agent = (release_t * waiting.float()).max(dim=1).values
                    update_mask = waiting.any(dim=1) & ~self.agent_idle
                    if update_mask.any():
                        self.agent_arrival_time = torch.where(update_mask, release_per_agent,
                                                              self.agent_arrival_time)
                        self.agent_next_decision = torch.where(update_mask, release_per_agent,
                                                               self.agent_next_decision)

        ready_to_finish = (proc & self.task_feasible_assignment & ~self.task_finished
                           & (ct >= self.task_time_finish))
        if ready_to_finish.any():
            self._finish_task_batch(ready_to_finish)
        self._update_returned_agents_batch(active)

    def _start_task_batch(self, start_mask, max_arrivals):
        start_mask = start_mask & ~self.task_feasible_assignment
        if not start_mask.any():
            return
        finish_times = max_arrivals + self.task_exec_times
        self.task_feasible_assignment = self.task_feasible_assignment | start_mask
        self.task_time_start = torch.where(start_mask, max_arrivals, self.task_time_start)
        self.task_time_finish = torch.where(start_mask, finish_times, self.task_time_finish)
        members_of_started = self.task_members & start_mask.unsqueeze(-1)
        agent_is_starting = members_of_started.any(dim=1)
        if agent_is_starting.any():
            agent_finish = (finish_times.unsqueeze(-1) * members_of_started.float()).sum(dim=1)
            self.agent_arrival_time = torch.where(agent_is_starting, agent_finish, self.agent_arrival_time)
            self.agent_next_decision = torch.where(agent_is_starting, agent_finish, self.agent_next_decision)
            started_now = members_of_started & (self.current_time.unsqueeze(1) >= max_arrivals).unsqueeze(-1)
            self.agent_assigned = self.agent_assigned | started_now.any(dim=1)

    def _finish_task_batch(self, finish_mask):
        finish_mask = finish_mask & ~self.task_finished
        if not finish_mask.any():
            return
        device = self.device
        self.task_finished = self.task_finished | finish_mask
        self.task_assigned_to = torch.where(finish_mask, torch.tensor(-1, device=device), self.task_assigned_to)
        released = self.task_members & finish_mask.unsqueeze(-1)
        any_released = released.any(dim=1)
        if not any_released.any():
            return
        ct = self.current_time.unsqueeze(1)
        self.agent_idle = self.agent_idle | any_released
        self.agent_current_target = torch.where(any_released, torch.tensor(-1, device=device),
                                                self.agent_current_target)
        self.agent_arrival_time = torch.where(any_released, torch.tensor(float("inf"), device=device),
                                              self.agent_arrival_time)
        self.agent_next_decision = torch.where(any_released, ct.expand_as(self.agent_next_decision),
                                               self.agent_next_decision)
        self.agent_last_arrival_time = torch.where(any_released, ct.expand_as(self.agent_last_arrival_time),
                                                   self.agent_last_arrival_time)
        self.agent_assigned = self.agent_assigned & ~any_released
        task_nodes = self.task_topo_node.unsqueeze(-1).expand_as(released)
        new_nodes = (task_nodes * released.long()).sum(dim=1)
        self.agent_topo_node = torch.where(any_released, new_nodes, self.agent_topo_node)
        self._update_agent_distances_batch(any_released)

    def _abandon_members_batch(self, abandon_mask):
        """Release task members (B, T, A) and make them idle at the task."""
        if not abandon_mask.any():
            return
        device = self.device
        self.task_members = self.task_members & ~abandon_mask
        any_abandoned = abandon_mask.any(dim=1)
        if not any_abandoned.any():
            return
        no_members_left = abandon_mask.any(dim=-1) & ~self.task_members.any(dim=-1)
        if no_members_left.any():
            self.task_assigned_to = torch.where(no_members_left, torch.tensor(-1, device=device),
                                                self.task_assigned_to)
        ct = self.current_time.unsqueeze(1)
        task_nodes = self.task_topo_node.unsqueeze(-1).expand_as(abandon_mask)
        agent_new_node = (task_nodes * abandon_mask.long()).sum(dim=1)
        self.agent_idle = self.agent_idle | any_abandoned
        self.agent_current_target = torch.where(any_abandoned, torch.tensor(-1, device=device),
                                                self.agent_current_target)
        self.agent_arrival_time = torch.where(any_abandoned, torch.tensor(float("inf"), device=device),
                                              self.agent_arrival_time)
        self.agent_next_decision = torch.where(any_abandoned, ct.expand_as(self.agent_next_decision),
                                               self.agent_next_decision)
        self.agent_last_arrival_time = torch.where(any_abandoned, ct.expand_as(self.agent_last_arrival_time),
                                                   self.agent_last_arrival_time)
        self.agent_assigned = self.agent_assigned & ~any_abandoned
        self.agent_topo_node = torch.where(any_abandoned, agent_new_node, self.agent_topo_node)
        self._update_agent_distances_batch(any_abandoned)

    def _update_returned_agents_batch(self, active):
        device = self.device
        valid_agents = torch.arange(self.MAX_AGENTS, device=device).unsqueeze(0) < self.n_agents.unsqueeze(1)
        check_mask = active & self._all_tasks_feasible_batch()
        if not check_mask.any():
            return
        can_return = (check_mask.unsqueeze(1) & valid_agents & ~self.agent_returned
                      & (self.agent_current_task < 0) & (self.agent_current_target < 0)
                      & (self.agent_last_arrival_time <= self.current_time.unsqueeze(1) + 1e-6))
        if can_return.any():
            self.agent_returned = self.agent_returned | can_return
            self.agent_idle = self.agent_idle | can_return
            self.agent_current_target = torch.where(can_return, torch.tensor(-1, device=device),
                                                    self.agent_current_target)
            self.agent_arrival_time = torch.where(can_return, torch.tensor(float("inf"), device=device),
                                                  self.agent_arrival_time)
            self.agent_next_decision = torch.where(can_return, torch.tensor(float("nan"), device=device),
                                                   self.agent_next_decision)
            for b in can_return.any(dim=1).nonzero(as_tuple=True)[0].tolist():
                for ai in can_return[b].nonzero(as_tuple=True)[0].tolist():
                    self.agent_topo_node[b, ai] = self._agent_depot_node(b, ai)
                    self._update_agent_distances(b, ai)

    def _agent_update_batch(self, active):
        """Batched _agent_update."""
        device = self.device
        B, A = self.batch_dim, self.MAX_AGENTS
        valid_agents = torch.arange(A, device=device).unsqueeze(0) < self.n_agents.unsqueeze(1)
        proc = active.unsqueeze(1) & valid_agents
        ct = self.current_time.unsqueeze(1)
        all_feasible = self._all_tasks_feasible_batch().unsqueeze(1)

        returned = proc & self.agent_returned
        if returned.any():
            self.agent_next_decision = torch.where(returned, torch.tensor(float("nan"), device=device),
                                                   self.agent_next_decision)
        no_task = proc & ~self.agent_returned & (self.agent_current_task < 0)
        if no_task.any():
            self.agent_next_decision = torch.where(no_task & all_feasible & self.agent_idle,
                                                   ct.expand_as(self.agent_next_decision),
                                                   self.agent_next_decision)
            self.agent_next_decision = torch.where(no_task & all_feasible & ~self.agent_idle,
                                                   self.agent_arrival_time, self.agent_next_decision)
            self.agent_next_decision = torch.where(
                no_task & ~all_feasible & ~torch.isnan(self.agent_next_decision),
                torch.tensor(float("inf"), device=device), self.agent_next_decision)
            self.agent_assigned = self.agent_assigned & ~no_task

        has_task = proc & ~self.agent_returned & (self.agent_current_task >= 0)
        if not has_task.any():
            return
        current_tasks = self.agent_current_task.clamp(min=0)
        task_feasible = torch.gather(self.task_feasible_assignment.long(), 1, current_tasks).bool()
        task_finish = torch.gather(self.task_time_finish, 1, current_tasks)
        task_start = torch.gather(self.task_time_start, 1, current_tasks)
        b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, A)
        a_idx = torch.arange(A, device=device).unsqueeze(0).expand(B, A)
        is_member = self.task_members[b_idx, current_tasks, a_idx]
        working = has_task & task_feasible & is_member
        if working.any():
            self.agent_next_decision = torch.where(working, task_finish, self.agent_next_decision)
            self.agent_arrival_time = torch.where(working, task_finish, self.agent_arrival_time)
            self.agent_assigned = self.agent_assigned | (working & (ct >= task_start))
        waiting = has_task & ~working
        if waiting.any():
            release_time = self.agent_last_arrival_time + self.max_time
            self.agent_next_decision = torch.where(waiting, release_time, self.agent_next_decision)
            self.agent_arrival_time = torch.where(waiting, release_time, self.agent_arrival_time)
            self.agent_assigned = self.agent_assigned & ~waiting

    def _next_decision_batch(self, active):
        """Batched _next_decision: (next_times, finished_agents, blocked_agents)."""
        device = self.device
        valid_agents = torch.arange(self.MAX_AGENTS, device=device).unsqueeze(0) < self.n_agents.unsqueeze(1)
        inf = torch.tensor(float("inf"), device=device)
        times = torch.where(self.agent_no_choice & valid_agents, inf, self.agent_next_decision.clone())
        times_for_min = torch.where(torch.isnan(times) | ~valid_agents | self.agent_returned, inf, times)
        next_times = times_for_min.min(dim=1).values
        all_inf = torch.isinf(next_times) & active
        if all_inf.any():
            fallback = torch.where(valid_agents & ~self.agent_no_choice & ~self.agent_returned,
                                   self.agent_last_arrival_time,
                                   torch.tensor(float("-inf"), device=device)).max(dim=1).values
            fallback = torch.where(torch.isinf(fallback) & (fallback < 0), self.current_time, fallback)
            next_times = torch.where(all_inf, fallback, next_times)
        finished_agents = ((torch.abs(times_for_min - next_times.unsqueeze(1)) <= 1e-6)
                           & valid_agents & active.unsqueeze(1))
        blocked_agents = (torch.isinf(times_for_min) & ~torch.isinf(next_times).unsqueeze(1)
                          & (self.agent_last_arrival_time <= next_times.unsqueeze(1) + 1e-6)
                          & valid_agents & active.unsqueeze(1) & ~self.agent_returned)
        return next_times, finished_agents, blocked_agents

    def _all_tasks_feasible_batch(self):
        valid_tasks = torch.arange(self.MAX_TASKS, device=self.device).unsqueeze(0) < self.n_tasks.unsqueeze(1)
        return (self.task_feasible_assignment | ~valid_tasks).all(dim=1)

    def _agent_can_contribute_batch(self, br: torch.Tensor) -> torch.Tensor:
        """(B, MAX_AGENTS, MAX_TASKS): robot can cover part of the open requirement."""
        task_excluded = self.task_finished[br] | self.task_feasible_assignment[br]
        already_member = self.task_members[br].permute(0, 2, 1)
        residual = self.task_status[br].clamp(min=0)
        use_requirement = (residual.sum(dim=-1) <= 0).unsqueeze(-1)
        residual = torch.where(use_requirement, self.task_requirements[br].clamp(min=0), residual)
        contribution = torch.minimum(residual.unsqueeze(1), self.agent_capability[br].float().unsqueeze(2))
        can_contribute = contribution.sum(dim=-1) > 0
        return (can_contribute & ~task_excluded.unsqueeze(1) & ~already_member
                & self.task_active_mask[br].unsqueeze(1))

    def _agent_has_decision_action_batch(self):
        """(B, A): robot has a task it can contribute to, or all coalitions are complete."""
        valid_agents = (torch.arange(self.MAX_AGENTS, device=self.device).unsqueeze(0)
                        < self.n_agents.unsqueeze(1))
        eligible = valid_agents & ~self.agent_returned & self.agent_idle
        has_task_action = self._agent_can_contribute_batch(self._batch_range).any(dim=2)
        can_return = self._all_tasks_feasible_batch().unsqueeze(1).expand_as(eligible)
        return eligible & (has_task_action | (can_return & ~self.agent_returned))

    # ------------------------------------------------------------ observation
    def _normalize_env_indices(self, env_index) -> torch.Tensor:
        if env_index is None:
            return self._batch_range
        if isinstance(env_index, int):
            return torch.tensor([env_index], device=self.device)
        return env_index.to(self.device).long().reshape(-1)

    def _refresh_feature_caches(self, env_indices=None):
        if env_indices is None:
            self._cached_action_mask = self._build_action_mask()
            self._cached_topo_summary = torch.stack(
                [self._build_topology_summary(b) for b in range(self.batch_dim)], dim=0)
            return
        idx = self._normalize_env_indices(env_indices)
        self._cached_action_mask[idx] = self._build_action_mask(idx)
        if self._cached_topo_summary is None:
            self._cached_topo_summary = torch.stack(
                [self._build_topology_summary(b) for b in range(self.batch_dim)], dim=0)
        else:
            for i in idx.tolist():
                self._cached_topo_summary[i] = self._build_topology_summary(i)

    def _count_norm(self) -> float:
        return float(self.count_norm) if self.count_norm else float(max(self.MAX_AGENTS, 1))

    def _build_node_features(self, br: torch.Tensor) -> torch.Tensor:
        """Node features (B, MAX_GRAPH_NODES, NODE_FEAT_DIM).

        Slots (K = N_TASK_TYPES), by node type:
          task   [0:K) open requirement, [K:2K) requirement, 2K exec time,
                 2K+1 finished, 2K+2 coalition complete, 2K+3 multi-type task,
                 2K+4 #members, 2K+5 #released members, 2K+6 remaining exec
                 time, 2K+7 waiting time of the first member
          depot  [0:K) capability, 2K+1 #idle robots, 2K+2 #robots
          robot  [0:K) capability, 2K+1 idle, 2K+2 travel progress,
                 2K+3 working, 2K+4 returned
          all    2K+8 elapsed time, 2K+9 zero, 2K+10 node type (0/1/2),
                 2K+11 remaining time
        Padding nodes are zero except slot 0 = -1.
        """
        B, K = br.numel(), self.N_TASK_TYPES
        T, S, A = self.MAX_TASKS, self.MAX_SPECIES, self.MAX_AGENTS
        feats = torch.zeros(B, self.MAX_GRAPH_NODES, self.NODE_FEAT_DIM, device=self.device)
        d0, a0 = T, self.AGENT_NODE_START
        max_req = float(self.MAX_REQUIREMENT)
        max_time = max(self.max_time, 1e-6)
        cur_time = self.current_time[br].unsqueeze(1)

        # tasks
        feats[:, :T, 0:K] = self.task_status[br].clamp(min=0) / max_req
        feats[:, :T, K:2 * K] = self.task_requirements[br] / max_req
        feats[:, :T, 2 * K] = self.task_exec_times[br]
        feats[:, :T, 2 * K + 1] = self.task_finished[br].float()
        feats[:, :T, 2 * K + 2] = self.task_feasible_assignment[br].float()
        feats[:, :T, 2 * K + 3] = self.task_is_coalition[br].float()
        feats[:, :T, 2 * K + 4] = self.task_members[br].float().sum(dim=-1) / self._count_norm()
        feats[:, :T, 2 * K + 5] = self.task_abandoned_count[br].sum(dim=-1) / self._count_norm()
        remaining = (self.task_time_finish[br] - cur_time).clamp(min=0)
        feats[:, :T, 2 * K + 6] = remaining / max_time
        members = self.task_members[br]
        min_arrival = self.task_member_arrival[br].masked_fill(~members, float("inf")).min(dim=-1).values
        waiting = members.any(dim=-1) & ~self.task_feasible_assignment[br]
        raw_wait = (cur_time - min_arrival).clamp(min=0) / max_time
        feats[:, :T, 2 * K + 7] = torch.where(waiting, raw_wait, torch.zeros_like(raw_wait)).clamp(max=1.0)

        # depots (one per species)
        sp_range = torch.arange(S, device=self.device).unsqueeze(0)
        depot_active = sp_range < self.n_species[br].unsqueeze(1)
        feats[:, d0:d0 + S, :K] = self.species_capability[br].float()
        agent_valid = (torch.arange(A, device=self.device).unsqueeze(0) < self.n_agents[br].unsqueeze(1))
        species_match = ((self.agent_species_id[br].unsqueeze(2) == sp_range.unsqueeze(1))
                         & agent_valid.unsqueeze(2))
        n_total = species_match.float().sum(dim=1)
        n_idle = (species_match & self.agent_idle[br].unsqueeze(2)).float().sum(dim=1)
        feats[:, d0:d0 + S, 2 * K + 1] = n_idle / self._count_norm()
        feats[:, d0:d0 + S, 2 * K + 2] = n_total / self._count_norm()
        feats[:, d0:d0 + S, 2 * K + 10] = 1.0

        # robots
        feats[:, a0:a0 + A, :K] = self.agent_capability[br].float()
        feats[:, a0:a0 + A, 2 * K + 1] = self.agent_idle[br].float()
        feats[:, a0:a0 + A, 2 * K + 3] = self.agent_assigned[br].float()
        feats[:, a0:a0 + A, 2 * K + 4] = self.agent_returned[br].float()
        progress = 1.0 - (self.agent_arrival_time[br] - cur_time).clamp(min=0) / max_time
        feats[:, a0:a0 + A, 2 * K + 2] = torch.where(~self.agent_idle[br], progress,
                                                      torch.zeros_like(progress))
        feats[:, a0:a0 + A, 2 * K + 10] = 2.0

        # time features of all present nodes
        current = self.current_time[br]
        elapsed = (current / max_time).unsqueeze(1)
        remaining_time = ((self.max_time - current) / max_time).clamp(min=0.0, max=1.0).unsqueeze(1)
        task_present = self.task_active_mask[br]
        for start, n, present in ((0, T, task_present), (d0, S, depot_active), (a0, A, agent_valid)):
            zeros = torch.zeros(B, n, device=self.device)
            feats[:, start:start + n, 2 * K + 8] = torch.where(present, elapsed.expand(B, n), zeros)
            feats[:, start:start + n, 2 * K + 11] = torch.where(present, remaining_time.expand(B, n), zeros)

        # padding
        task_inactive = torch.arange(T, device=self.device).unsqueeze(0) >= self.n_tasks[br].unsqueeze(1)
        feats[:, :T][task_inactive] = 0.0
        feats[:, :T, 0].masked_fill_(task_inactive, -1.0)
        feats[:, d0:d0 + S][~depot_active] = 0.0
        feats[:, d0:d0 + S, 0].masked_fill_(~depot_active, -1.0)
        feats[:, a0:a0 + A][~agent_valid] = 0.0
        feats[:, a0:a0 + A, 0].masked_fill_(~agent_valid, -1.0)
        return feats

    def _build_topology_summary(self, idx: int) -> torch.Tensor:
        """Template one-hot (4), #rooms, #passages, mean passage direction and
        waiting time, and per passage (direction, time until free, valid)."""
        spec = self.topology_specs[idx]
        sim = self.gate_simulators[idx]
        summary = torch.zeros(self.TOPOLOGY_SUMMARY_DIM, device=self.device)
        if spec is None or sim is None:
            return summary
        template_idx = {"open": 0, "corridor": 1, "T_junction": 2, "cross": 3}.get(spec.template, 3)
        summary[template_idx] = 1.0
        summary[4] = min(float(len(spec.room_centers)) / 4.0, 1.0)
        summary[5] = min(float(spec.n_gates) / 16.0, 1.0)
        self._sync_traffic(idx)
        la = self._traffic_la[idx]
        bn_feats = sim.passage_features(float(self.current_time[idx].item()),
                                        la.passage_release if la is not None else {},
                                        max_slots=self.N_PASSAGE_SLOTS)
        valid = [f for f in bn_feats if f[2] > 0]
        if valid:
            summary[6] = sum(1.0 for f in valid if f[0] != 0.0) / len(valid)
            summary[7] = sum(f[1] for f in valid) / len(valid)
        for i, (dir_enc, norm_wait, is_active) in enumerate(bn_feats):
            summary[8 + 3 * i: 11 + 3 * i] = torch.tensor([dir_enc, norm_wait, is_active])
        return summary

    def observation(self, agent) -> torch.Tensor:
        br = self._batch_range
        B = self.batch_dim
        node_feats = self._build_node_features(br)
        edge_attr = self.graph_dist_matrix[br].clone()
        n_nodes = edge_attr.shape[1]
        task_inactive = (torch.arange(self.MAX_TASKS, device=self.device).unsqueeze(0)
                         >= self.n_tasks[br].unsqueeze(1))
        absent = ~self.task_active_mask[br] | task_inactive
        edge_attr[:, :self.MAX_TASKS, :].masked_fill_(absent.unsqueeze(2).expand(B, self.MAX_TASKS, n_nodes), 0.0)
        edge_attr[:, :, :self.MAX_TASKS].masked_fill_(absent.unsqueeze(1).expand(B, n_nodes, self.MAX_TASKS), 0.0)

        indicator = torch.zeros(B, self.MAX_AGENTS, device=self.device)
        active_a = self.active_agent_idx
        valid = (active_a >= 0) & (active_a < self.MAX_AGENTS)
        indicator[br[valid], active_a[valid]] = 1.0
        decision_flag = self.selection_mode.float().unsqueeze(1)
        if self._cached_topo_summary is None:
            self._cached_topo_summary = torch.stack(
                [self._build_topology_summary(b) for b in range(self.batch_dim)], dim=0)
        return torch.cat([node_feats.reshape(B, -1), edge_attr.reshape(B, -1), indicator,
                          decision_flag, self._cached_topo_summary], dim=-1)

    # ---------------------------------------------------------------- actions
    def _build_action_mask(self, env_indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(B, MAX_AGENTS, ACTION_DIM) mask; only the active robot's row is used."""
        br = self._batch_range if env_indices is None else self._normalize_env_indices(env_indices)
        B = br.numel()
        mask = torch.zeros(B, self.MAX_AGENTS, self.ACTION_DIM, dtype=torch.bool, device=self.device)
        can_contribute = self._agent_can_contribute_batch(br)
        agent_eligible = self.agent_idle[br] & ~self.agent_returned[br]
        not_done = ~self.episode_done[br]
        active_a = self.active_agent_idx[br].long()
        a_returned = self.agent_returned[br].gather(1, active_a.unsqueeze(1)).squeeze(1)
        a_idle = self.agent_idle[br].gather(1, active_a.unsqueeze(1)).squeeze(1)
        active_valid = not_done & (active_a < self.n_agents[br]) & ~a_returned & a_idle
        fallback = not_done & ~active_valid
        if fallback.any():
            fb_idx = fallback.nonzero(as_tuple=True)[0]
            mask[fb_idx, active_a[fb_idx], 0] = True
        if active_valid.any():
            vi = active_valid.nonzero(as_tuple=True)[0]
            va = active_a[vi]
            row = torch.zeros(len(vi), self.ACTION_DIM, dtype=torch.bool, device=self.device)
            row[:, 1:self.MAX_TASKS + 1] = can_contribute[vi, va]
            row[:, 0] = agent_eligible[vi, va]
            mask[vi, va] = row
            no_act = ~row.any(dim=-1)
            if no_act.any():
                mask[vi[no_act], active_a[vi[no_act]], 0] = True
        return mask

    def _u_to_discrete(self, u_val):
        if (not torch.is_floating_point(u_val) or bool((u_val > 1.0).any().item())
                or bool((u_val < -1.0).any().item())):
            return u_val.long().clamp(0, self.ACTION_DIM - 1)
        # VMAS encoding of discrete actions as u in [-1, 1]
        n = self.ACTION_DIM
        action = ((u_val + 1.0) / 2.0 * (n - 2)).round().long().clamp(0, n - 2) + 1
        action = torch.where(u_val.abs() < 1.0 / max(n - 1, 1), torch.zeros_like(action), action)
        return action.clamp(0, n - 1)

    def process_action(self, agent):
        actions = self._u_to_discrete(agent.action.u[:, 0])
        for b in range(self.batch_dim):
            if self.episode_done[b]:
                continue
            ri = int(self.active_agent_idx[b].item())
            if ri >= int(self.n_agents[b].item()) or self.agent_returned[b, ri] or not self.agent_idle[b, ri]:
                continue
            a = int(actions[b].item())
            if a == 0:
                if self._agent_can_return(b, ri):
                    self._execute_depot_return(b, ri)
                    # a robot that chooses to return is not polled again
                    self.agent_returned[b, ri] = True
                    self.agent_next_decision[b, ri] = float("nan")
                continue
            ti = a - 1
            if 0 <= ti < int(self.n_tasks[b].item()) and self._agent_can_contribute(b, ri, ti):
                self._execute_assignment(b, ri, ti)

    # ----------------------------------------------------------------- reward
    def post_step(self):
        self._find_next_active_agent_batch()
        # catch the traffic simulation up with the env clock so that realised
        # passage waits are booked in this transition
        for b in range(self.batch_dim):
            self._sync_traffic(b)
        valid_tasks = (torch.arange(self.MAX_TASKS, device=self.device).unsqueeze(0)
                       < self.n_tasks.unsqueeze(1))
        new_pot = self._compute_potential()
        shaping = self.shaping_weight * (self.shaping_gamma * new_pot - self.prev_potential)
        self.prev_potential = new_pot
        self._step_reward = self._makespan_step_reward(valid_tasks) + shaping
        self.world.agents[0].state.pos = torch.zeros(self.batch_dim, 2, device=self.device)
        alive = (~self.episode_done).nonzero(as_tuple=True)[0]
        if 0 < alive.numel() < self.batch_dim:
            self._refresh_feature_caches(alive)
        else:
            self._refresh_feature_caches()

    def _makespan_step_reward(self, valid_tasks: torch.Tensor) -> torch.Tensor:
        """-(c' - c) / T_ref on the clock c = min(time, T_max); a failed episode is
        charged up to T_max.  With gamma = 1 the return is -T_sch / T_ref if every
        task is finished and -T_max / T_ref otherwise."""
        clock = self.current_time.clamp(max=self.max_time)
        failed = self.episode_done & ~(self.task_finished | ~valid_tasks).all(dim=-1)
        clock = torch.where(failed, torch.full_like(clock, self.max_time), clock)
        clock = torch.maximum(clock, self.prev_reward_clock)
        reward = -(clock - self.prev_reward_clock) / self.reward_scale
        self.prev_reward_clock = clock
        return reward

    def _compute_potential_single(self, idx):
        """Shaping potential: fraction of finished tasks."""
        nt = int(self.n_tasks[idx].item())
        return 0.0 if nt <= 0 else float(self.task_finished[idx, :nt].float().sum().item()) / nt

    def _compute_potential(self):
        return self.task_finished.float().sum(dim=-1) / self.n_tasks.float().clamp(min=1.0)

    def reward(self, agent):
        return self._step_reward

    def done(self):
        return self.episode_done

    def info(self, agent):
        valid_tasks = (torch.arange(self.MAX_TASKS, device=self.device).unsqueeze(0)
                       < self.n_tasks.unsqueeze(1))
        valid_agents = (torch.arange(self.MAX_AGENTS, device=self.device).unsqueeze(0)
                        < self.n_agents.unsqueeze(1))
        n_agents_f = self.n_agents.float().clamp(min=1)
        members = self.task_members
        waiting_tasks = members.any(dim=-1) & valid_tasks & ~self.task_feasible_assignment
        min_arrival = self.task_member_arrival.masked_fill(~members, float("inf")).min(dim=-1).values
        raw_wait = (self.current_time.unsqueeze(1) - min_arrival).clamp(min=0)
        return {
            "action_mask": self._cached_action_mask[self._batch_range, self.active_agent_idx],
            "makespan": self.current_time.clone(),
            "success_rate": ((self.task_finished & valid_tasks).float().sum(dim=1)
                             / self.n_tasks.float().clamp(min=1)),
            "coalition_wait": (raw_wait * waiting_tasks.float()).sum(dim=1) / n_agents_f,
            "travel_dist": (self.agent_travel_dist * valid_agents.float()).sum(dim=1),
            "gate_wait": (self.agent_total_gate_wait * valid_agents.float()).sum(dim=1) / n_agents_f,
        }
