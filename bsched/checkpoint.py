"""Policy checkpoints: weights plus plain metadata, loadable with weights_only=True.

Format:
    {"format": "bsched_policy", "version": 1,
     "metadata": {"architecture": "ours" | "attention_rl",
                  "model_config": {...}, "env_kwargs": {...}, "max_steps": int,
                  "algorithm_config": {...}, "seed": int, "training": {...}},
     "policy_state_dict": {...}, "policy_sha256": str}
"""

from __future__ import annotations

import copy
import hashlib
import os
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping

import torch

FORMAT_NAME = "bsched_policy"
FORMAT_VERSION = 1
ARCHITECTURES = ("ours", "attention_rl")


def policy_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Digest of tensor names, dtypes, shapes and bytes."""
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        value = state_dict[key].detach().cpu().contiguous()
        for field in (key.encode(), str(value.dtype).encode(), repr(tuple(value.shape)).encode(),
                      value.view(torch.uint8).numpy().tobytes()):
            digest.update(len(field).to_bytes(8, "big"))
            digest.update(field)
    return digest.hexdigest()


def save_policy(path, state_dict: Mapping[str, torch.Tensor], metadata: Mapping[str, Any]) -> None:
    if metadata.get("architecture") not in ARCHITECTURES:
        raise ValueError(f"architecture must be one of {ARCHITECTURES}")
    state = OrderedDict((k, v.detach().cpu().contiguous().clone()) for k, v in state_dict.items())
    payload = {"format": FORMAT_NAME, "version": FORMAT_VERSION,
               "metadata": copy.deepcopy(dict(metadata)), "policy_state_dict": state,
               "policy_sha256": policy_sha256(state)}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    os.close(fd)
    try:
        torch.save(payload, tmp)
        load_policy(tmp)
        os.replace(tmp, target)
    finally:
        Path(tmp).unlink(missing_ok=True)


def load_policy(path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT_NAME:
        raise ValueError(f"{path} is not a {FORMAT_NAME} checkpoint")
    if payload.get("version") != FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint version {payload.get('version')!r}")
    if policy_sha256(payload["policy_state_dict"]) != payload["policy_sha256"]:
        raise ValueError(f"{path}: policy SHA-256 mismatch")
    return payload


def model_config_from_metadata(metadata: Mapping[str, Any], model_patch: Mapping[str, Any] | None = None):
    """Model config of a checkpoint; model_patch enlarges the entity slots
    (max_tasks / max_agents / max_graph_nodes / agent_node_start) for instances
    beyond the training sizes (the weights do not depend on them)."""
    from bsched.models.policy import AttentionRLConfig, TopologyGNNConfig

    config = dict(metadata["model_config"])
    if model_patch:
        unknown = set(model_patch) - set(config)
        if unknown:
            raise ValueError(f"unknown model_config fields {sorted(unknown)}")
        config.update(model_patch)
    cls = TopologyGNNConfig if metadata["architecture"] == "ours" else AttentionRLConfig
    return cls(**config)


def build_experiment(path, *, device: str = "cpu", n_envs: int = 1, max_steps: int | None = None,
                     env_patch: Mapping[str, Any] | None = None,
                     model_patch: Mapping[str, Any] | None = None, runtime_dir=None):
    """Rebuild a BenchMARL experiment around a checkpoint's policy (no training state).

    The returned experiment exposes ``policy`` and ``test_env``; call
    ``experiment.close()`` when done.
    """
    from benchmarl.algorithms import MappoConfig
    from benchmarl.experiment import Experiment, ExperimentConfig
    from bsched.task import TASK_NAME, SchedulingTask

    payload = load_policy(path)
    metadata = payload["metadata"]
    env_kwargs = dict(metadata["env_kwargs"])
    env_kwargs.update(env_patch or {})
    task = SchedulingTask(name=TASK_NAME, config={
        "max_steps": int(max_steps if max_steps is not None else metadata["max_steps"]),
        "env_kwargs": env_kwargs})

    config = ExperimentConfig.get_from_yaml()
    config.sampling_device = device
    config.train_device = device
    config.buffer_device = "cpu"
    config.share_policy_params = True
    config.prefer_continuous_actions = False
    config.max_n_frames = n_envs
    config.max_n_iters = None
    config.on_policy_collected_frames_per_batch = n_envs
    config.on_policy_n_envs_per_worker = n_envs
    config.on_policy_minibatch_size = n_envs
    config.on_policy_n_minibatch_iters = 1
    config.evaluation = False
    config.evaluation_interval = n_envs
    config.evaluation_episodes = n_envs
    config.render = False
    config.loggers = []
    config.create_json = False
    config.checkpoint_interval = 0
    config.checkpoint_at_end = False
    owner = None
    if runtime_dir is None:
        owner = tempfile.TemporaryDirectory(prefix="bsched_eval_")
        runtime_dir = owner.name
    Path(runtime_dir).mkdir(parents=True, exist_ok=True)
    config.save_folder = str(runtime_dir)
    config.restore_file = None

    experiment = Experiment(
        task=task,
        algorithm_config=MappoConfig(**metadata["algorithm_config"]),
        model_config=model_config_from_metadata(metadata, model_patch),
        critic_model_config=model_config_from_metadata(metadata, model_patch),
        seed=int(metadata["seed"]), config=config, callbacks=[])
    experiment._runtime_dir_owner = owner     # removed together with the experiment
    experiment.policy.load_state_dict(payload["policy_state_dict"], strict=True)
    experiment.policy.eval()
    experiment.checkpoint_metadata = copy.deepcopy(metadata)
    return experiment


def close_experiment(experiment) -> None:
    """Close an experiment from build_experiment and remove its temporary folder."""
    try:
        experiment.close()
    finally:
        owner = getattr(experiment, "_runtime_dir_owner", None)
        if owner is not None:
            owner.cleanup()
            experiment._runtime_dir_owner = None
