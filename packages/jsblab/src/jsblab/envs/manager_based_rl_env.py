# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted by jsblab from mjlab/envs/manager_based_rl_env.py.

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from jsbsim_torch import FlightState
from jsbsim_torch.models import ConfiguredSimulation

from jsblab.envs.types import ResetExtras, StepExtras, VecEnvObs, VecEnvStepReturn
from jsblab.managers.action_manager import ActionManager, ActionTermCfg, ControlValue
from jsblab.managers.event_manager import EventManager, EventTermCfg
from jsblab.managers.observation_manager import ObservationGroupCfg, ObservationManager
from jsblab.managers.reward_manager import RewardManager, RewardTermCfg
from jsblab.managers.termination_manager import TerminationManager, TerminationTermCfg


@dataclass(frozen=True, kw_only=True)
class ManagerBasedRlEnvCfg:
    """A flight task over the backend's control clock and named input layout."""

    max_episode_length: int
    observations: dict[str, ObservationGroupCfg]
    rewards: dict[str, RewardTermCfg] = field(default_factory=dict)
    terminations: dict[str, TerminationTermCfg] = field(default_factory=dict)
    is_finite_horizon: bool = False
    clip_actions: float | None = None
    actions: dict[str, ActionTermCfg] | None = None
    fixed_controls: dict[str, ControlValue] = field(default_factory=dict)
    reset_events: dict[str, EventTermCfg] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.max_episode_length) is not int or self.max_episode_length < 1:
            raise ValueError("max_episode_length must be a positive control-step count.")
        clip = self.clip_actions
        if clip is not None and (not math.isfinite(clip) or clip <= 0):
            raise ValueError("clip_actions must be positive and finite.")
        reserved = {"physics_fault", "observation_fault", "episode_limit"}
        if self.terminations.keys() & reserved:
            raise ValueError(f"Reserved termination term names: {sorted(reserved)}")


class ManagerBasedRlEnv:
    """Headless batched environment with same-step selective auto-reset."""

    is_vector_env = True

    @torch.no_grad()
    def __init__(self, cfg: ManagerBasedRlEnvCfg, runtime: ConfiguredSimulation):
        self.cfg = cfg
        self.runtime = runtime
        self.sim = runtime.simulation
        self.num_envs = self.sim.num_envs
        self.device = self.sim.device
        self.dtype = self.sim.dtype
        self.max_episode_length = cfg.max_episode_length
        self.episode_length_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.action_manager = ActionManager(cfg.actions, cfg.fixed_controls, self)
        self.num_actions = self.action_manager.total_action_dim
        self.reset_terminated = torch.zeros_like(self.episode_length_buf, dtype=torch.bool)
        self.reset_time_outs = torch.zeros_like(self.reset_terminated)
        self.event_manager = EventManager(cfg.reset_events, self)
        self.observation_manager = ObservationManager(cfg.observations, self)
        self.reward_manager = RewardManager(cfg.rewards, self)
        self.termination_manager = TerminationManager(cfg.terminations, self)
        self._reset_idx(self.sim.env_indices(), advance_random=False)
        self._observations, self._observation_fault = self.observation_manager.compute()

    @property
    def physics_dt(self) -> float:
        return self.sim.config.dt

    @property
    def step_dt(self) -> float:
        return self.sim.config.control_dt

    @property
    def last_action(self) -> torch.Tensor:
        """Backend command from the last step, cleared on reset."""
        return self.action_manager.processed_action

    def read_state(self) -> FlightState:
        """Read an owned snapshot of the backend's flight and system state."""
        return self.sim.read_state()

    def get_observations(self) -> VecEnvObs:
        """Return the latest observation snapshot. Treat its tensors as read-only."""
        return self._observations.copy()

    @torch.no_grad()
    def reset(
        self,
        *,
        env_ids: torch.Tensor | None = None,
        state: FlightState | None = None,
    ) -> tuple[VecEnvObs, ResetExtras]:
        ids = self.sim.env_indices(env_ids)
        log = {}
        if ids.numel():
            log = self._reset_idx(ids, state=state)
            observations, invalid = self.observation_manager.compute(env_ids=ids)
            self._update_reset_observations(ids, observations, invalid)
        elif state is not None:
            raise ValueError("A reset state requires at least one environment.")
        return self.get_observations(), {
            "log": log,
            "observation_fault": self._observation_fault.clone(),
        }

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """Advance one control step and save the transition before resetting."""
        raw_action, processed_action = self.action_manager.process_action(action)
        result = self.runtime.step(processed_action)
        self.action_manager.commit(raw_action, processed_action)
        self.episode_length_buf += 1

        final_obs, observation_fault = self.observation_manager.compute()
        terminated, truncated, term_dones = self.termination_manager.compute()
        physics_fault = result.fault_codes != 0
        episode_limit = self.episode_length_buf >= self.max_episode_length
        term_dones.update(
            physics_fault=physics_fault,
            observation_fault=observation_fault,
            episode_limit=episode_limit,
        )
        terminated |= physics_fault | observation_fault
        if self.cfg.is_finite_horizon:
            terminated |= episode_limit
        else:
            truncated |= episode_limit
        truncated &= ~terminated
        self.reset_terminated = terminated
        self.reset_time_outs = truncated

        reward, reward_terms = self.reward_manager.compute(dt=self.step_dt)
        reset_ids = (terminated | truncated).nonzero(as_tuple=False).flatten()
        log = {}
        self._observations = final_obs
        self._observation_fault = observation_fault
        if reset_ids.numel():
            log = self._reset_idx(reset_ids)
            log.update(
                {
                    f"/episode/termination/{name}": done[reset_ids].to(self.dtype)
                    for name, done in term_dones.items()
                }
            )
            observations, invalid = self.observation_manager.compute(env_ids=reset_ids)
            self._update_reset_observations(reset_ids, observations, invalid)

        extras: StepExtras = {
            "log": log,
            "final_obs": final_obs.copy(),
            "terminated": terminated,
            "truncated": truncated,
            "termination_terms": term_dones,
            "reward_terms": reward_terms,
            "fault_codes": result.fault_codes,
            "raw_actions": raw_action,
            "processed_actions": processed_action,
        }
        return self.get_observations(), reward, terminated, truncated, extras

    def _reset_idx(
        self,
        env_ids: torch.Tensor,
        *,
        state: FlightState | None = None,
        advance_random: bool = True,
    ) -> dict[str, torch.Tensor]:
        if state is None:
            state = self.event_manager.prepare_reset(
                env_ids, advance_random=advance_random
            )
        self.runtime.reset(env_ids, state=state, advance_random=advance_random)
        log = self.reward_manager.reset(env_ids)
        log["/episode/length"] = self.episode_length_buf[env_ids].to(self.dtype)
        self.episode_length_buf[env_ids] = 0
        self.action_manager.reset(env_ids)
        self.termination_manager.reset(env_ids)
        self.observation_manager.reset(env_ids)
        return log

    def _update_reset_observations(
        self,
        env_ids: torch.Tensor,
        observations: VecEnvObs,
        invalid: torch.Tensor,
    ) -> None:
        self._observations = {
            name: value.index_copy(0, env_ids, observations[name][env_ids])
            for name, value in self._observations.items()
        }
        self._observation_fault = self._observation_fault.index_copy(
            0, env_ids, invalid[env_ids]
        )

    def close(self) -> None:
        """Provide the VecEnv lifecycle hook for the headless runtime."""
