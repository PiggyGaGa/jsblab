# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
# MuJoCo bindings adapted to jsbsim_torch; SCP-023, ENV-001/005/006, TST-360/361.
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import ClassVar

import torch
from jsbsim_torch.sim import CounterRandom

from jsblab.envs.mdp.terminations import time_out
from jsblab.managers import (
    ActionManager,
    ActionTermCfg,
    CommandManager,
    CommandTermCfg,
    CurriculumManager,
    CurriculumTermCfg,
    EventManager,
    EventTermCfg,
    MetricsManager,
    MetricsTermCfg,
    NullCommandManager,
    NullCurriculumManager,
    NullMetricsManager,
    NullRecorderManager,
    ObservationGroupCfg,
    ObservationManager,
    RecorderManager,
    RecorderTermCfg,
    RewardManager,
    RewardTermCfg,
    TerminationManager,
    TerminationTermCfg,
)
from jsblab.scene import Scene, SceneCfg
from jsblab.sim import SimulationCfg
from jsblab.utils import random as random_utils
from jsblab.utils.noise.sampling import sampling_scope
from jsblab.utils.spaces import Box, batch_space
from jsblab.utils.spaces import Dict as DictSpace
from jsblab.viewer.viewer_config import ViewerConfig


@dataclass(kw_only=True)
class ManagerBasedRlEnvCfg:
    decimation: int
    scene: SceneCfg
    observations: dict[str, ObservationGroupCfg] = field(default_factory=dict)
    actions: dict[str, ActionTermCfg] = field(default_factory=dict)
    events: dict[str, EventTermCfg] = field(default_factory=dict)
    seed: int | None = None
    sim: SimulationCfg = field(default_factory=SimulationCfg)
    episode_length_s: float | None = 0.0
    """Optional control horizon in seconds. None disables the time limit in play."""
    rewards: dict[str, RewardTermCfg] = field(default_factory=dict)
    terminations: dict[str, TerminationTermCfg] = field(default_factory=dict)
    commands: dict[str, CommandTermCfg] = field(default_factory=dict)
    curriculum: dict[str, CurriculumTermCfg] = field(default_factory=dict)
    metrics: dict[str, MetricsTermCfg] = field(default_factory=dict)
    recorders: dict[str, RecorderTermCfg] = field(default_factory=dict)
    is_finite_horizon: bool = False
    auto_reset: bool = True
    scale_rewards_by_dt: bool = True
    viewer: ViewerConfig = field(
        default_factory=lambda: ViewerConfig(distance=80.0, elevation=-20.0)
    )


def _snapshot(observations):
    return {
        name: value.clone() if isinstance(value, torch.Tensor) else _snapshot(value)
        for name, value in observations.items()
    }


class ManagerBasedRlEnv:
    is_vector_env = True
    metadata: ClassVar[dict[str, list[None]]] = {"render_modes": [None]}

    def __init__(
        self,
        cfg: ManagerBasedRlEnvCfg,
        device: str = "cpu",
        render_mode=None,
        *,
        runtime=None,
    ):
        if render_mode is not None:
            raise NotImplementedError(
                "The flight backend currently provides headless execution."
            )
        if cfg.episode_length_s is not None and (
            not math.isfinite(cfg.episode_length_s) or cfg.episode_length_s <= 0
        ):
            raise ValueError("episode_length_s must be positive and finite.")
        if cfg.terminations.keys() & {
            "physics_fault",
            "observation_fault",
            "episode_limit",
        }:
            raise ValueError(
                "Flight fault and episode-limit diagnostic names are reserved."
            )
        if any(term.per_substep for term in cfg.metrics.values() if term is not None):
            raise NotImplementedError(
                "Per-physics-substep metrics need a backend sampling hook; use control-step metrics."
            )
        self.cfg = cfg
        if cfg.seed is None and runtime is not None:
            cfg.seed = runtime.random.seed
        cfg.seed = self.seed(42 if cfg.seed is None else cfg.seed)
        self.scene = Scene(
            cfg.scene,
            device=device,
            sim_cfg=cfg.sim,
            decimation=cfg.decimation,
            seed=cfg.seed,
            runtime=runtime,
        )
        self.runtime = self.scene.runtime
        self.sim = self.runtime.simulation
        self.dtype = self.sim.dtype
        self.render_mode = render_mode
        self.common_step_counter = self._sim_step_counter = 0
        # Only interactive viewers opt into elapsed host timing.
        self.last_physics_seconds: float | None = None
        self.episode_length_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._manual_reset_pending = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.reset_terminated = torch.zeros_like(self._manual_reset_pending)
        self.reset_time_outs = torch.zeros_like(self.reset_terminated)
        self.extras = {"log": {}}
        self.obs_buf = {}
        self._initialized = False
        self._reset_candidate = None
        self.load_managers()

    @property
    def num_envs(self):
        return self.scene.num_envs

    @property
    def device(self):
        return self.sim.device

    @property
    def physics_dt(self):
        return self.sim.config.dt

    @property
    def step_dt(self):
        return self.sim.config.control_dt

    @property
    def max_episode_length_s(self):
        return self.cfg.episode_length_s

    @property
    def max_episode_length(self):
        if self.max_episode_length_s is None:
            return None
        return math.ceil(self.max_episode_length_s / self.step_dt)

    @property
    def unwrapped(self):
        return self

    @property
    def num_actions(self):
        return self.action_manager.total_action_dim

    @property
    def last_action(self):
        return self.scene.controls

    def read_state(self):
        return self.sim.read_state()

    def load_managers(self):
        # mjlab's manager order and optional/null implementations are retained.
        self.event_manager = EventManager(self.cfg.events, self)
        self.command_manager = (
            CommandManager(self.cfg.commands, self)
            if self.cfg.commands
            else NullCommandManager()
        )
        self.action_manager = ActionManager(self.cfg.actions, self)
        self.observation_manager = ObservationManager(self.cfg.observations, self)
        self.termination_manager = TerminationManager(self.cfg.terminations, self)
        self.reward_manager = RewardManager(
            self.cfg.rewards, self, scale_by_dt=self.cfg.scale_rewards_by_dt
        )
        self.curriculum_manager = (
            CurriculumManager(self.cfg.curriculum, self)
            if self.cfg.curriculum
            else NullCurriculumManager()
        )
        self.metrics_manager = (
            MetricsManager(self.cfg.metrics, self)
            if self.cfg.metrics
            else NullMetricsManager()
        )
        self.recorder_manager = (
            RecorderManager(self.cfg.recorders, self)
            if self.cfg.recorders
            else NullRecorderManager()
        )
        self._configure_env_spaces()
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")

    @torch.no_grad()
    def reset(self, *, seed=None, env_ids=None, options=None):
        if seed is not None and seed != self.cfg.seed:
            raise ValueError(
                "Set the flight runtime seed at construction; live reseeding needs a new environment."
            )
        ids = self.sim.env_indices(env_ids)
        if options is not None and set(options) - {"state"}:
            raise ValueError("The flight reset options only support an explicit state.")
        if not ids.numel() and options is not None and options.get("state") is not None:
            raise ValueError(
                "An explicit reset state requires selected environment rows."
            )
        self.extras = {"log": {}}
        if ids.numel():
            self._reset_idx(
                ids, state=None if options is None else options.get("state")
            )
            self.command_manager.compute(dt=0.0, env_ids=ids)
            observations = self.observation_manager.compute(
                update_history=True, env_ids=ids if self._initialized else None
            )
            if self._initialized:
                for name, value in observations.items():
                    if isinstance(value, torch.Tensor):
                        value = self.obs_buf[name].index_copy(0, ids, value[ids])
                    self.obs_buf[name] = value
            else:
                self.obs_buf = observations
            self._initialized = True
            self.recorder_manager.record_post_reset(ids)
        self.extras["observation_fault"] = self.observation_manager.invalid_envs.clone()
        return _snapshot(self.obs_buf), dict(self.extras)

    @torch.no_grad()
    def step(self, action):
        if not self._initialized:
            self.reset()
        if (
            not isinstance(action, torch.Tensor)
            or action.shape != (self.num_envs, self.num_actions)
            or action.dtype != self.dtype
            or action.device != self.device
        ):
            raise ValueError(
                "Actions must match the environment batch, layout, dtype and device."
            )
        if torch.any(self._manual_reset_pending):
            raise RuntimeError(
                "Reset completed environments before the next step when auto_reset=False."
            )
        self.extras = {"log": {}}
        self.action_manager.process_action(action)
        self.action_manager.apply_action()
        command = self.scene.controls.clone()
        # ConfiguredSimulation owns held controls and all RK4 physics substeps.
        physics_start = (
            time.perf_counter() if self.last_physics_seconds is not None else None
        )
        result = self.runtime.step(command)
        if physics_start is not None:
            self.last_physics_seconds = time.perf_counter() - physics_start
        self._sim_step_counter += self.cfg.decimation
        self.episode_length_buf += 1
        self.common_step_counter += 1
        observation_fault = self.observation_manager.validate_current_terms()
        self.termination_manager.compute()
        terminated = self.termination_manager.terminated.clone()
        truncated = self.termination_manager.time_outs.clone()
        reasons = {
            name: self.termination_manager.get_term(name).clone()
            for name in self.termination_manager.active_terms
        }
        fault_codes = result.fault_codes.clone()
        physics_fault = fault_codes != 0
        limit = time_out(self)
        reasons.update(
            physics_fault=physics_fault,
            observation_fault=observation_fault,
            episode_limit=limit,
        )
        terminated |= physics_fault | observation_fault
        if self.cfg.is_finite_horizon:
            terminated |= limit
        else:
            truncated |= limit
        truncated &= ~terminated
        self.reset_terminated, self.reset_time_outs = terminated, truncated
        self.reset_buf = terminated | truncated
        reward = self.reward_manager.compute(dt=self.step_dt).clone()
        self.reward_buf = reward
        reward_terms = {
            name: self.reward_manager.get_term(name).clone()
            for name in self.reward_manager.active_terms
        }
        self.metrics_manager.compute()
        for mode in ("step", "interval"):
            if mode in self.event_manager.available_modes:
                self.event_manager.apply(mode=mode, dt=self.step_dt)
        # Keep mjlab's old-command reward and next-command observation phases.
        self.command_manager.compute(dt=self.step_dt)
        final_obs = _snapshot(self.observation_manager.compute(update_history=True))
        observation_fault |= self.observation_manager.invalid_envs
        reasons["observation_fault"] = observation_fault
        terminated |= observation_fault
        truncated &= ~terminated
        self.reset_buf = terminated | truncated
        ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.obs_buf = final_obs
        if ids.numel() and self.cfg.auto_reset:
            self.recorder_manager.record_pre_reset(ids)
            self._reset_idx(ids)
            self.command_manager.compute(dt=0.0, env_ids=ids)
            observations = self.observation_manager.compute(
                update_history=True, env_ids=ids
            )
            self.obs_buf = _snapshot(final_obs)
            for name, value in observations.items():
                if isinstance(value, torch.Tensor):
                    self.obs_buf[name] = self.obs_buf[name].index_copy(
                        0, ids, value[ids]
                    )
                else:
                    self.obs_buf[name] = value
            self.recorder_manager.record_post_reset(ids)
        elif ids.numel():
            self._manual_reset_pending[ids] = True
        self.extras.update(
            final_obs=final_obs,
            fault_codes=fault_codes,
            terminated=terminated,
            truncated=truncated,
            termination_terms=reasons,
            reward_terms=reward_terms,
            raw_actions=action.clone(),
            processed_actions=command,
        )
        self.recorder_manager.record_post_step()
        return _snapshot(self.obs_buf), reward, terminated, truncated, dict(self.extras)

    def get_observations(self):
        if not self._initialized:
            self.reset()
        return _snapshot(self.obs_buf)

    def _reset_idx(self, env_ids, *, state=None):
        self.curriculum_manager.compute(env_ids=env_ids)
        self._reset_candidate = (
            self.sim.read_initial_state(env_ids) if state is None else state
        )
        self._reset_ids = env_ids
        self._reset_episodes = self.runtime.episodes[env_ids] + int(self._initialized)
        try:
            if state is None and "reset" in self.event_manager.available_modes:
                self.event_manager.apply(
                    mode="reset",
                    env_ids=env_ids,
                    global_env_step_count=self._sim_step_counter // self.cfg.decimation,
                )
            self.runtime.reset(
                env_ids, state=self._reset_candidate, advance_random=self._initialized
            )
        finally:
            self._reset_candidate = None
        self.scene.reset(env_ids)
        # Preserve mjlab's reset ordering and standard episode log keys.
        for manager in (
            self.observation_manager,
            self.action_manager,
            self.reward_manager,
            self.metrics_manager,
            self.curriculum_manager,
            self.command_manager,
            self.event_manager,
            self.termination_manager,
        ):
            with sampling_scope(self, env_ids=env_ids):
                self.extras["log"].update(manager.reset(env_ids))
        self.episode_length_buf[env_ids] = 0
        self._manual_reset_pending[env_ids] = False

    @property
    def reset_state(self):
        if self._reset_candidate is None:
            raise RuntimeError("Reset state may only be changed by a reset event.")
        return self._reset_candidate

    def reset_uniform(self, width, *, stream):
        random = CounterRandom(
            self.runtime.random.seed, self.runtime.random.identities[self._reset_ids]
        )
        return random.uniform(
            torch.zeros_like(self._reset_episodes),
            width,
            stream=stream,
            episode=self._reset_episodes,
            dtype=self.dtype,
        )

    def _configure_env_spaces(self):
        self.single_observation_space = DictSpace()
        for name, dimensions in self.observation_manager.group_obs_dim.items():
            if self.observation_manager.group_obs_concatenate[name]:
                space = Box(shape=dimensions)
            else:
                space = DictSpace(
                    spaces={
                        term: Box(shape=shape)
                        for term, shape in zip(
                            self.observation_manager.active_terms[name],
                            dimensions,
                            strict=True,
                        )
                    }
                )
            self.single_observation_space.spaces[name] = space
        self.single_action_space = Box(shape=(self.action_manager.total_action_dim,))
        self.observation_space = batch_space(
            self.single_observation_space, self.num_envs
        )
        self.action_space = batch_space(self.single_action_space, self.num_envs)

    def render(self):
        return None

    def close(self):
        try:
            self.recorder_manager.close()
        finally:
            self.sim.use_eager_physics()

    @staticmethod
    def seed(seed=-1):
        if seed == -1:
            seed = int(torch.randint(0, 10_000, ()).item())
        random_utils.seed_rng(seed)
        return seed
