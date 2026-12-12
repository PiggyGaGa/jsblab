# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted by jsblab from mjlab/managers/observation_manager.py.

"""Compute ordered groups of batched observation terms."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from jsblab.managers.manager_base import ManagerBase, ManagerTermBaseCfg
from jsblab.utils.buffers import CircularBuffer
from jsblab.utils.noise import GaussianNoiseCfg, UniformNoiseCfg
from jsblab.utils.noise.noise_cfg import ObservationNoise

if TYPE_CHECKING:
    from jsblab.envs import ManagerBasedRlEnv
    from jsblab.envs.types import VecEnvObs


@dataclass
class ObservationTermCfg(ManagerTermBaseCfg):
    """A pure [N,D] term with optional noise, scaling, delay, and history."""

    clip: tuple[float, float] | None = None
    scale: tuple[float, ...] | float | torch.Tensor | None = None
    noise: UniformNoiseCfg | GaussianNoiseCfg | None = None
    history_length: int = 0
    delay_steps: int = 0


@dataclass
class ObservationGroupCfg:
    """Concatenate named terms in insertion order along the feature axis."""

    terms: dict[str, ObservationTermCfg]
    enable_corruption: bool = False


class ObservationManager(ManagerBase):
    def __init__(self, cfg: dict[str, ObservationGroupCfg], env: ManagerBasedRlEnv):
        self.cfg = deepcopy(cfg)
        self._widths: dict[tuple[str, str], int] = {}
        self._noise: dict[tuple[str, str], ObservationNoise] = {}
        self._buffers: dict[tuple[str, str], CircularBuffer] = {}
        super().__init__(env)

    @property
    def active_terms(self) -> dict[str, list[str]]:
        return {name: list(group.terms) for name, group in self.cfg.items()}

    def reset(self, env_ids: torch.Tensor) -> None:
        for group in self.cfg.values():
            self._reset_terms(group.terms.values(), env_ids)

    def compute(
        self, *, env_ids: torch.Tensor | None = None
    ) -> tuple[VecEnvObs, torch.Tensor]:
        """Append a transition frame or backfill the selected reset rows."""
        observations = {}
        invalid = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        noise_keys = None
        if self._noise:
            # Policy runners may set the episode length independently of physics time.
            noise_keys = (self._env.sim.physics_steps, self._env.runtime.episodes)
        for group_name, group in self.cfg.items():
            fields = []
            for term_name, term_cfg in group.terms.items():
                key = (group_name, term_name)
                obs = term_cfg.func(self._env, **term_cfg.params)
                if not isinstance(obs, torch.Tensor) or obs.ndim != 2 or obs.shape[1] < 1:
                    raise ValueError(f"Observation {group_name}/{term_name} needs [N,D].")
                width = self._widths.setdefault(key, obs.shape[1])
                self._check_term_tensor(
                    f"{group_name}/{term_name}",
                    obs,
                    (self.num_envs, width),
                    self._env.dtype,
                )
                finite = torch.isfinite(obs)
                noise = self._noise.get(key)
                if noise is not None and noise_keys is not None:
                    obs = noise.apply(obs, self._env.runtime.random, *noise_keys)
                    finite &= torch.isfinite(obs)
                scale = term_cfg.scale
                if term_cfg.clip is not None:
                    obs = obs.clip(*term_cfg.clip)
                if scale is not None:
                    assert isinstance(scale, torch.Tensor)
                    if scale.ndim == 1 and scale.shape[0] != width:
                        raise ValueError(
                            f"Scale width for {group_name}/{term_name} must match the term."
                        )
                    obs = obs * scale
                    finite &= torch.isfinite(obs)
                invalid |= ~finite.all(dim=1)
                frame = torch.where(finite, obs, 0.0)
                buffer = self._buffers.get(key)
                if buffer is not None:
                    if env_ids is None:
                        buffer.append(frame)
                    else:
                        buffer.backfill(frame, env_ids)
                    history_length = max(1, term_cfg.history_length)
                    frame = buffer.oldest_frames(history_length).reshape(self.num_envs, -1)
                fields.append(frame)
            observations[group_name] = torch.cat(fields, dim=-1)
        return observations, invalid

    def _prepare_terms(self) -> None:
        if not self.cfg:
            raise ValueError("At least one observation group is required.")
        limit = torch.finfo(self._env.dtype).max
        for group_name, group in self.cfg.items():
            if not group.terms:
                raise ValueError(f"Observation group {group_name!r} needs a term.")
            for name, term_cfg in group.terms.items():
                key = (group_name, name)
                history = term_cfg.history_length
                delay = term_cfg.delay_steps
                for field_name, value in (("history_length", history), ("delay_steps", delay)):
                    if type(value) is not int or value < 0:
                        raise ValueError(
                            f"{field_name} for {group_name}/{name} must be a nonnegative integer."
                        )
                if history or delay:
                    self._buffers[key] = CircularBuffer(
                        max(1, history) + delay, self.num_envs, self.device
                    )
                if group.enable_corruption and term_cfg.noise is not None:
                    self._noise[key] = term_cfg.noise.build(self._env.dtype, self.device)
                if term_cfg.clip is not None:
                    low, high = term_cfg.clip
                    if not -limit <= low <= high <= limit:
                        raise ValueError(f"Invalid clip for observation {group_name}/{name}.")
                if term_cfg.scale is not None:
                    scale = torch.as_tensor(
                        term_cfg.scale, device=self.device, dtype=self._env.dtype
                    ).detach().clone()
                    if scale.ndim > 1 or not bool(torch.isfinite(scale).all()):
                        raise ValueError(f"Invalid scale for observation {group_name}/{name}.")
                    term_cfg.scale = scale
                self._resolve_common_term_cfg(term_cfg)
