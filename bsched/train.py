"""Train a scheduling policy with MAPPO (BenchMARL).

Defaults reproduce the paper's configuration:

    python -m bsched.train --model ours --seed 0 --save-folder runs/ours_s0
    python -m bsched.train --model attention_rl --seed 0 --save-folder runs/attention_rl_s0
    python -m bsched.train --model ours --no-topo-distance --seed 0 --save-folder runs/wo_dist_s0

Training distribution: 15-50 tasks, 3-5 robot species with 2-5 robots each,
task execution time U[1, 5], T_max = 200, at most 300 decisions per episode,
passage contention ON in half of the episodes.  Reward: elapsed time
normalised by the greedy makespan of the instance plus completion shaping
(gamma = 1).  The final policy is written to <save-folder>/policy.pt.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from tensordict import TensorDictBase
from torchrl.collectors import SyncDataCollector

from benchmarl.algorithms import MappoConfig
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.experiment.callback import Callback

from bsched.checkpoint import save_policy
from bsched.env.scheduling_env import BottleneckSchedulingEnv as Env
from bsched.models.policy import AttentionRLConfig, TopologyGNNConfig
from bsched.task import TASK_NAME, SchedulingTask

ENV_KWARGS = dict(
    tasks_range=(15, 50),
    species_range=(3, 5),
    agents_per_species_range=(2, 5),
    task_exec_time_range=(1.0, 5.0),
    max_time=200.0,
    topology_templates=("cross",),
    enable_gate_queue=True,
    gate_mix=True,
    gate_mix_ratio=0.5,
    makespan_ref="greedy",
    shaping_weight=1.0,
    shaping_gamma=1.0,
)
MAX_STEPS = 300


class ScheduleCallback(Callback):
    """Cosine entropy decay and linear learning-rate decay to 0."""

    def __init__(self, entropy_start=0.02, entropy_end=0.001, entropy_anneal_fraction=0.6):
        super().__init__()
        self.entropy_start = entropy_start
        self.entropy_end = entropy_end
        self.entropy_anneal_fraction = entropy_anneal_fraction
        self._base_lrs = None

    def on_batch_collected(self, batch: TensorDictBase):
        exp = self.experiment
        max_frames = exp.config.get_max_n_frames(exp.on_policy)
        progress = min(exp.total_frames / max_frames, 1.0)
        t = min(progress / self.entropy_anneal_fraction, 1.0)
        entropy_coef = self.entropy_end + 0.5 * (self.entropy_start - self.entropy_end) * (1.0 + math.cos(math.pi * t))
        for loss_module in exp.losses.values():
            loss_module.entropy_coef = entropy_coef
        opts = [opt for group_opts in exp.optimizers.values() for opt in group_opts.values()]
        if self._base_lrs is None:
            self._base_lrs = [[pg["lr"] for pg in opt.param_groups] for opt in opts]
        for opt, base in zip(opts, self._base_lrs):
            for pg, lr0 in zip(opt.param_groups, base):
                pg["lr"] = lr0 * (1.0 - progress)


class _FlattenWorkersCollector:
    """Iterates a multi-worker collector with the worker and env dims merged."""

    def __init__(self, collector):
        self._collector = collector

    def __iter__(self):
        for batch in self._collector:
            if batch.ndim == 3:
                batch = batch.reshape(-1, batch.shape[-1])
            yield batch

    def __getattr__(self, name):
        return getattr(self._collector, name)


def make_model_config(model: str, use_topo_distance: bool = True):
    common = dict(embedding_dim=128, n_heads=8, n_global_layers=2,
                  max_graph_nodes=Env.MAX_GRAPH_NODES, max_agents=Env.MAX_AGENTS,
                  max_tasks=Env.MAX_TASKS, agent_node_start=Env.AGENT_NODE_START,
                  node_feat_dim=Env.NODE_FEAT_DIM, topology_summary_dim=Env.TOPOLOGY_SUMMARY_DIM)
    if model == "ours":
        return TopologyGNNConfig(n_gnn_layers=3, use_topo_distance=use_topo_distance, **common)
    if model == "attention_rl":
        if not use_topo_distance:
            raise ValueError("--no-topo-distance applies to --model ours")
        return AttentionRLConfig(encoder_layers=1, cross_decoder_layers=1, **common)
    raise ValueError(f"unknown model {model!r}")


def train(model="ours", use_topo_distance=True, seed=0, frames=9_984_000, lr=1e-4,
          frames_per_batch=6400, n_envs=128, n_workers=64, minibatch_size=800,
          n_minibatch_iters=4, device="cuda:0" if torch.cuda.is_available() else "cpu",
          save_folder="runs/default", loggers=("csv",)):
    save_folder = Path(save_folder)
    save_folder.mkdir(parents=True, exist_ok=True)
    if device.startswith("cuda"):
        torch.cuda.set_device(int(device.split(":")[-1]) if ":" in device else 0)
        if n_workers > 1:   # CUDA tensors are shared with the worker processes
            torch.cuda.memory._set_allocator_settings("expandable_segments:False")
    if n_envs % n_workers or frames_per_batch % n_envs:
        raise ValueError("n_envs must be a multiple of n_workers and frames_per_batch a multiple of n_envs")

    cfg = ExperimentConfig.get_from_yaml()
    cfg.sampling_device = "cpu"          # the simulator runs Python loops on CPU
    cfg.train_device = device
    cfg.share_policy_params = True
    cfg.prefer_continuous_actions = False
    cfg.gamma = 1.0
    cfg.lr = lr
    cfg.clip_grad_val = 5.0
    cfg.max_n_frames = frames
    cfg.max_n_iters = None
    cfg.on_policy_collected_frames_per_batch = frames_per_batch
    cfg.on_policy_n_envs_per_worker = n_envs // n_workers
    cfg.on_policy_minibatch_size = minibatch_size
    cfg.on_policy_n_minibatch_iters = n_minibatch_iters
    cfg.evaluation = False
    cfg.evaluation_interval = (50_000 // frames_per_batch) * frames_per_batch
    cfg.evaluation_episodes = 20
    cfg.evaluation_deterministic_actions = True
    cfg.exploration_eps_init = 0.0
    cfg.exploration_eps_end = 0.0
    cfg.render = False
    cfg.loggers = list(loggers)
    cfg.project_name = TASK_NAME
    cfg.save_folder = str(save_folder)
    cfg.checkpoint_interval = 0
    cfg.checkpoint_at_end = False

    algorithm_config = MappoConfig(
        share_param_critic=True, clip_epsilon=0.2, entropy_coef=0.02, critic_coef=1.0,
        loss_critic_type="l2", lmbda=0.95, scale_mapping="biased_softplus_1.0",
        use_tanh_normal=False, minibatch_advantage=False)
    model_config = make_model_config(model, use_topo_distance)
    task = SchedulingTask(name=TASK_NAME, config={"max_steps": MAX_STEPS, "env_kwargs": dict(ENV_KWARGS)})

    experiment = Experiment(task=task, algorithm_config=algorithm_config, model_config=model_config,
                            critic_model_config=make_model_config(model, use_topo_distance),
                            seed=seed, config=cfg, callbacks=[ScheduleCallback()])
    n_params = sum(p.numel() for p in experiment.policy.parameters())
    print(f"model={model} use_topo_distance={use_topo_distance} seed={seed} policy params={n_params:,}")

    if n_workers > 1:
        # Environments in worker processes (throughput scales with processes);
        # the policy runs batched over all environments on the training device.
        from torchrl.envs import ParallelEnv
        experiment.collector.shutdown()
        penv = ParallelEnv(n_workers, experiment.env_func, mp_start_method="spawn")
        penv.set_seed(seed)
        experiment.collector = _FlattenWorkersCollector(SyncDataCollector(
            penv, experiment.policy, env_device="cpu", policy_device=device, storing_device="cpu",
            frames_per_batch=experiment.config.collected_frames_per_batch(experiment.on_policy),
            total_frames=experiment.config.get_max_n_frames(experiment.on_policy)))
    for loss_module in experiment.losses.values():
        loss_module.to(device)
    experiment.run()

    metadata = {
        "architecture": model,
        "model_config": dataclasses.asdict(model_config),
        "env_kwargs": {k: list(v) if isinstance(v, tuple) else v for k, v in ENV_KWARGS.items()},
        "max_steps": MAX_STEPS,
        "algorithm_config": dataclasses.asdict(algorithm_config),
        "seed": int(seed),
        "training": {"total_frames": int(experiment.total_frames),
                     "n_iters_performed": int(experiment.n_iters_performed)},
    }
    save_policy(save_folder / "policy.pt", experiment.policy.state_dict(), metadata)
    print(f"saved {save_folder / 'policy.pt'}")
    return experiment


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["ours", "attention_rl"], default="ours")
    ap.add_argument("--no-topo-distance", action="store_true",
                    help="ablation: zero the topological distances at the model input")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=9_984_000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-envs", type=int, default=128)
    ap.add_argument("--n-workers", type=int, default=64, help="collector processes")
    ap.add_argument("--frames-per-batch", type=int, default=6400)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-folder", default="runs/default")
    a = ap.parse_args()
    train(model=a.model, use_topo_distance=not a.no_topo_distance, seed=a.seed, frames=a.frames,
          lr=a.lr, n_envs=a.n_envs, n_workers=a.n_workers, frames_per_batch=a.frames_per_batch,
          device=a.device, save_folder=a.save_folder)


if __name__ == "__main__":
    main()
