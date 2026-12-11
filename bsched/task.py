"""BenchMARL task wrapping the VMAS scheduling environment."""

from __future__ import annotations

import copy
from typing import Callable, Dict, List, Optional

import torch
from tensordict import TensorDictBase

try:
    from torchrl.data import BoundedTensorSpec, CompositeSpec
except ImportError:  # newer torchrl
    from torchrl.data import Bounded as BoundedTensorSpec, Composite as CompositeSpec
from torchrl.envs import EnvBase, Transform
from torchrl.envs.libs.vmas import VmasEnv

from benchmarl.environments.common import TaskClass
from benchmarl.utils import DEVICE_TYPING

from bsched.env.scheduling_env import BottleneckSchedulingEnv

TASK_NAME = "bottleneck_scheduling"


def _unbatched_observation_spec(env):
    if hasattr(env, "unbatched_observation_spec"):
        return env.unbatched_observation_spec
    return env.observation_spec_unbatched


def _unbatched_action_spec(env):
    if hasattr(env, "unbatched_action_spec"):
        return env.unbatched_action_spec
    return env.action_spec_unbatched


class ActionMaskTransform(Transform):
    """Expose info/action_mask as the group's action_mask (used by MaskedCategorical)."""

    def __init__(self, group: str):
        self._in_key = (group, "info", "action_mask")
        self._out_key = (group, "action_mask")
        super().__init__(in_keys=[self._in_key], out_keys=[self._out_key])

    def _call(self, td: TensorDictBase) -> TensorDictBase:
        val = td.get(self._in_key, default=None)
        if val is not None:
            td.set(self._out_key, val.bool())
        return td

    def _reset(self, td: TensorDictBase, tensordict_reset: TensorDictBase) -> TensorDictBase:
        val = tensordict_reset.get(self._in_key, default=None)
        if val is not None:
            tensordict_reset.set(self._out_key, val.bool())
        return tensordict_reset

    forward = _call

    def transform_observation_spec(self, observation_spec):
        if self._in_key in observation_spec.keys(True, True):
            src_spec = observation_spec[self._in_key]
            observation_spec[self._out_key] = BoundedTensorSpec(
                low=False, high=True, shape=src_spec.shape, dtype=torch.bool, device=src_spec.device)
        return observation_spec


class SchedulingTask(TaskClass):
    """config = {"max_steps": int, "env_kwargs": {...BottleneckSchedulingEnv kwargs}}."""

    def get_env_fun(self, num_envs: int, continuous_actions: bool, seed: Optional[int],
                    device: DEVICE_TYPING) -> Callable[[], EnvBase]:
        config = copy.deepcopy(self.config)
        env_kwargs = config.get("env_kwargs", {})
        max_steps = config.get("max_steps", 300)
        return lambda: VmasEnv(scenario=BottleneckSchedulingEnv(), num_envs=num_envs,
                               continuous_actions=False, max_steps=max_steps, seed=seed,
                               device=device, categorical_actions=True, **env_kwargs)

    def supports_continuous_actions(self) -> bool:
        return False

    def supports_discrete_actions(self) -> bool:
        return True

    def has_render(self, env: EnvBase) -> bool:
        return False

    def max_steps(self, env: EnvBase) -> int:
        return self.config.get("max_steps", 300)

    def group_map(self, env: EnvBase) -> Dict[str, List[str]]:
        if hasattr(env, "group_map"):
            return env.group_map
        return {"agents": [agent.name for agent in env.agents]}

    def state_spec(self, env: EnvBase) -> Optional[CompositeSpec]:
        return None

    def action_mask_spec(self, env: EnvBase) -> Optional[CompositeSpec]:
        obs_spec = _unbatched_observation_spec(env).clone()
        result = CompositeSpec()
        for group in self.group_map(env):
            if "info" in obs_spec[group] and "action_mask" in obs_spec[group]["info"]:
                src_spec = obs_spec[group]["info"]["action_mask"]
                result[group] = CompositeSpec({"action_mask": BoundedTensorSpec(
                    low=False, high=True, shape=src_spec.shape, dtype=torch.bool, device=src_spec.device)})
        return None if result.is_empty() else result

    def observation_spec(self, env: EnvBase) -> CompositeSpec:
        obs_spec = _unbatched_observation_spec(env).clone()
        for group in self.group_map(env):
            if "info" in obs_spec[group]:
                del obs_spec[(group, "info")]
        return obs_spec

    def info_spec(self, env: EnvBase) -> Optional[CompositeSpec]:
        info_spec = _unbatched_observation_spec(env).clone()
        for group in self.group_map(env):
            del info_spec[(group, "observation")]
            if "info" in info_spec[group] and "action_mask" in info_spec[group]["info"]:
                del info_spec[(group, "info", "action_mask")]
                if info_spec[group]["info"].is_empty():
                    del info_spec[(group, "info")]
        for group in list(info_spec.keys()):
            if info_spec[group].is_empty():
                del info_spec[group]
        return None if info_spec.is_empty() else info_spec

    def action_spec(self, env: EnvBase) -> CompositeSpec:
        return _unbatched_action_spec(env)

    def get_env_transforms(self, env: EnvBase):
        return [ActionMaskTransform(group) for group in self.group_map(env)]

    @staticmethod
    def env_name() -> str:
        return TASK_NAME
