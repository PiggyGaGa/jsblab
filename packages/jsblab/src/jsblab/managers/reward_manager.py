# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted by jsblab from mjlab/managers/reward_manager.py.

"""Weighted per-step rewards and per-environment episode sums."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from jsblab.managers.manager_base import ManagerBase, ManagerTermBaseCfg

if TYPE_CHECKING:
    from jsblab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class RewardTermCfg(ManagerTermBaseCfg):
    weight: float
    scale_by_dt: bool = True
    """Integrate a reward rate. Disable for discrete and terminal rewards."""


class RewardManager(ManagerBase):
    def __init__(self, cfg: dict[str, RewardTermCfg], env: ManagerBasedRlEnv):
        self.cfg = deepcopy(cfg)
        super().__init__(env)
        self._episode_sums = {
            name: torch.zeros(self.num_envs, dtype=env.dtype, device=self.device)
            for name in self.cfg
        }

    @property
    def active_terms(self) -> list[str]:
        return list(self.cfg)

    def reset(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        extras = {}
        for name, total in self._episode_sums.items():
            extras[f"/episode/reward/{name}"] = total[env_ids]
            total[env_ids] = 0.0
        self._reset_terms(self.cfg.values(), env_ids)
        return extras

    def compute(self, dt: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        reward = torch.zeros(
            self.num_envs, dtype=self._env.dtype, device=self.device
        )
        contributions = {}
        for name, term_cfg in self.cfg.items():
            if term_cfg.weight == 0.0:
                contributions[name] = torch.zeros_like(reward)
                continue
            value = term_cfg.func(self._env, **term_cfg.params)
            self._check_term_tensor(name, value, (self.num_envs,), self._env.dtype)
            scale = dt if term_cfg.scale_by_dt else 1.0
            value = value * (term_cfg.weight * scale)
            value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
            reward += value
            self._episode_sums[name] += value
            contributions[name] = value
        return reward, contributions

    def _prepare_terms(self) -> None:
        for name, term_cfg in self.cfg.items():
            if not math.isfinite(term_cfg.weight):
                raise ValueError(f"Reward term {name!r} must have a finite weight.")
            self._resolve_common_term_cfg(term_cfg)
