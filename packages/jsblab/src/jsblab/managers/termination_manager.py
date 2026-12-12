# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted by jsblab from mjlab/managers/termination_manager.py.

"""Aggregate task termination and time-limit signals."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from jsblab.managers.manager_base import ManagerBase, ManagerTermBaseCfg

if TYPE_CHECKING:
    from jsblab.envs import ManagerBasedRlEnv


@dataclass
class TerminationTermCfg(ManagerTermBaseCfg):
    time_out: bool = False
    """Whether the term contributes to truncation."""


class TerminationManager(ManagerBase):
    def __init__(self, cfg: dict[str, TerminationTermCfg], env: ManagerBasedRlEnv):
        self.cfg = deepcopy(cfg)
        super().__init__(env)

    @property
    def active_terms(self) -> list[str]:
        return list(self.cfg)

    def reset(self, env_ids: torch.Tensor) -> None:
        self._reset_terms(self.cfg.values(), env_ids)

    def compute(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        truncated = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        terminated = torch.zeros_like(truncated)
        term_dones = {}
        for name, term_cfg in self.cfg.items():
            value = term_cfg.func(self._env, **term_cfg.params)
            self._check_term_tensor(name, value, (self.num_envs,), torch.bool)
            if term_cfg.time_out:
                truncated |= value
            else:
                terminated |= value
            term_dones[name] = value.clone()
        return terminated, truncated, term_dones

    def _prepare_terms(self) -> None:
        for term_cfg in self.cfg.values():
            self._resolve_common_term_cfg(term_cfg)
