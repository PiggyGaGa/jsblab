# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted by jsblab from mjlab/rl/vecenv_wrapper.py.

from __future__ import annotations

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from jsblab.envs import ManagerBasedRlEnv
from jsblab.envs.types import VecEnvObs


class RslRlVecEnvWrapper(VecEnv):
    """Translate the native Torch environment to rsl-rl's public VecEnv."""

    def __init__(self, env: ManagerBasedRlEnv):
        if env.dtype != torch.float32:
            raise ValueError("Use a float32 simulation with the rsl-rl adapter.")
        self.env = env
        self.cfg = env.cfg
        self.num_envs = env.num_envs
        self.device = env.device
        self.max_episode_length = env.max_episode_length
        self.num_actions = env.num_actions

    @property
    def unwrapped(self) -> ManagerBasedRlEnv:
        return self.env

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        current = self.env.episode_length_buf
        if (
            value.shape != current.shape
            or value.device != self.device
            or value.dtype != current.dtype
        ):
            raise ValueError("Expected int64 episode lengths [N] on the environment device.")
        current.copy_(value)

    def _to_tensordict(self, observations: VecEnvObs) -> TensorDict:
        return TensorDict(observations, batch_size=[self.num_envs], device=self.device)

    def get_observations(self) -> TensorDict:
        return self._to_tensordict(self.env.get_observations())

    def reset(self) -> tuple[TensorDict, dict]:
        observations, extras = self.env.reset()
        return self._to_tensordict(observations), dict(extras)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        obs, reward, terminated, truncated, extras = self.env.step(
            actions.to(self.device)
        )
        dones = (terminated | truncated).to(dtype=torch.long)
        wrapped_extras = {
            **extras,
            "time_outs": truncated,
            "final_obs": self._to_tensordict(extras["final_obs"]),
        }
        return self._to_tensordict(obs), reward, dones, wrapped_extras

    def close(self) -> None:
        self.env.close()
