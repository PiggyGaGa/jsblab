"""Event manager for orchestrating operations based on different simulation events."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
from zlib import crc32

import torch
from jsbsim_torch.sim import CounterRandom
from prettytable import PrettyTable

from jsblab.managers.manager_base import ManagerBase, ManagerTermBaseCfg
from jsblab.utils.noise.sampling import sampling_scope, uniform

if TYPE_CHECKING:
    from jsblab.envs import ManagerBasedRlEnv
    from jsblab.viewer.debug_visualizer import DebugVisualizer

EventMode = Literal["startup", "reset", "interval", "step"]


@dataclass(kw_only=True)
class EventTermCfg(ManagerTermBaseCfg):
    """Configuration for an event term.

    Event terms trigger operations at specific simulation events. They're commonly
    used for domain randomization, state resets, and periodic perturbations.

    The four modes determine when the event fires:

    - ``"startup"``: Once when the environment initializes. Use for parameters that
      should be randomized per-environment but stay constant within an episode (e.g.,
      domain randomization).

    - ``"reset"``: On every episode reset. Use for parameters that should vary between
      episodes (e.g., initial aircraft state, domain randomization).

    - ``"interval"``: Periodically during simulation, controlled by ``interval_range_s``.
      Use for perturbations that should happen during episodes (e.g., external
      disturbances).

    - ``"step"``: Every environment step, unconditionally on all envs. Use for terms that
      manage per-step state such as disturbance lifetimes.
    """

    mode: EventMode
    """When the event triggers: ``"startup"`` (once at init), ``"reset"`` (every
  episode), ``"interval"`` (periodically during simulation), or ``"step"`` (every
  environment step)."""

    interval_range_s: tuple[float, float] | None = None
    """Time range in seconds for interval mode. The next trigger time is uniformly
  sampled from ``[min, max]``. Required when ``mode="interval"``."""

    is_global_time: bool = False
    """Whether all environments share the same timer. If True, all envs trigger
  simultaneously. If False (default), each env has an independent timer that
  resets on episode reset. Only applies to ``mode="interval"``."""

    min_step_count_between_reset: int = 0
    """Minimum environment steps between triggers. Prevents the event from firing
  too frequently when episodes reset rapidly. Only applies to ``mode="reset"``.
  Set to 0 (default) to trigger on every reset."""


class EventManager(ManagerBase):
    """Manages event-based operations for the environment.

    The event manager triggers operations at different simulation events: startup
    (once at initialization), reset (on episode reset), or interval (periodically
    during simulation). Common uses include domain randomization and state resets.
    """

    _env: ManagerBasedRlEnv

    def __init__(self, cfg: dict[str, EventTermCfg], env: ManagerBasedRlEnv):
        self.cfg = deepcopy(cfg)
        self._timer_streams = {}
        self._mode_term_names: dict[EventMode, list[str]] = dict()
        self._mode_term_cfgs: dict[EventMode, list[EventTermCfg]] = dict()
        self._mode_class_term_cfgs: dict[EventMode, list[EventTermCfg]] = dict()

        super().__init__(env=env)

    def __str__(self) -> str:
        msg = f"<EventManager> contains {len(self._mode_term_names)} active terms.\n"
        for mode in self._mode_term_names:
            table = PrettyTable()
            table.title = f"Active Event Terms in Mode: '{mode}'"
            if mode == "interval":
                table.field_names = ["Index", "Name", "Interval time range (s)"]
                table.align["Name"] = "l"
                for index, (name, cfg) in enumerate(
                    zip(
                        self._mode_term_names[mode],
                        self._mode_term_cfgs[mode],
                        strict=False,
                    )
                ):
                    table.add_row([index, name, cfg.interval_range_s])
            else:
                table.field_names = ["Index", "Name"]
                table.align["Name"] = "l"
                for index, name in enumerate(self._mode_term_names[mode]):
                    table.add_row([index, name])
            msg += table.get_string()
            msg += "\n"
        return msg

    # Properties.

    @property
    def active_terms(self) -> dict[EventMode, list[str]]:
        return self._mode_term_names

    @property
    def available_modes(self) -> list[EventMode]:
        return list(self._mode_term_names.keys())

    # Methods.

    def get_term_cfg(self, term_name: str) -> EventTermCfg:
        """Get the configuration of a specific event term by name."""
        for mode in self._mode_term_names:
            if term_name in self._mode_term_names[mode]:
                index = self._mode_term_names[mode].index(term_name)
                return self._mode_term_cfgs[mode][index]
        raise ValueError(f"Event term '{term_name}' not found in active terms.")

    def reset(self, env_ids: torch.Tensor | None = None):
        for mode_cfg in self._mode_class_term_cfgs.values():
            for term_cfg in mode_cfg:
                term_cfg.func.reset(env_ids=env_ids)
        if env_ids is None:
            num_envs = self._env.num_envs
            ids: torch.Tensor | slice = slice(None)
        else:
            num_envs = len(env_ids)
            ids = env_ids
        # Iterate the full interval term list: _interval_term_time_left is parallel
        # to _mode_term_cfgs["interval"], not the class-only subset.
        if "interval" in self._mode_term_cfgs:
            for index, term_cfg in enumerate(self._mode_term_cfgs["interval"]):
                if not term_cfg.is_global_time:
                    assert term_cfg.interval_range_s is not None
                    lower, upper = term_cfg.interval_range_s
                    sampled_interval = (
                        self._sample_timer(term_cfg, num_envs, env_ids)
                        * (upper - lower)
                        + lower
                    )
                    self._interval_term_time_left[index][ids] = sampled_interval
        return {}

    def apply(
        self,
        mode: EventMode,
        env_ids: torch.Tensor | slice | None = None,
        dt: float | None = None,
        global_env_step_count: int | None = None,
    ):
        if mode == "interval" and dt is None:
            raise ValueError(
                f"Event mode '{mode}' requires the time-step of the environment."
            )
        if mode == "interval" and env_ids is not None:
            raise ValueError(
                f"Event mode '{mode}' does not require environment indices. This is an undefined behavior"
                " as the environment indices are computed based on the time left for each environment."
            )
        if mode == "reset" and global_env_step_count is None:
            raise ValueError(
                f"Event mode '{mode}' requires the total number of environment steps to be provided."
            )
        if mode == "step" and dt is None:
            raise ValueError(
                f"Event mode '{mode}' requires the time-step of the environment."
            )

        # Flight parameters are updated transactionally by backend event terms.

        for index, term_cfg in enumerate(self._mode_term_cfgs[mode]):
            if mode == "interval":
                time_left = self._interval_term_time_left[index]
                assert dt is not None
                time_left -= dt
                if term_cfg.is_global_time:
                    if time_left < 1e-6:
                        assert term_cfg.interval_range_s is not None
                        lower, upper = term_cfg.interval_range_s
                        sampled_interval = (
                            self._sample_timer(term_cfg, 1) * (upper - lower) + lower
                        )
                        self._interval_term_time_left[index][:] = sampled_interval
                        term_cfg.func(self._env, None, **term_cfg.params)
                else:
                    valid_env_ids = (time_left < 1e-6).nonzero().flatten()
                    if len(valid_env_ids) > 0:
                        assert term_cfg.interval_range_s is not None
                        lower, upper = term_cfg.interval_range_s
                        sampled_time = (
                            self._sample_timer(
                                term_cfg, len(valid_env_ids), valid_env_ids
                            )
                            * (upper - lower)
                            + lower
                        )
                        self._interval_term_time_left[index][valid_env_ids] = (
                            sampled_time
                        )
                        term_cfg.func(self._env, valid_env_ids, **term_cfg.params)
            elif mode == "step":
                term_cfg.func(self._env, None, **term_cfg.params)
            elif mode == "reset":
                assert global_env_step_count is not None
                # Reset events require concrete indices: callers (e.g. ManagerBasedRlEnv)
                # resolve None to all environments upstream. Enforce that here so a future
                # caller passing None fails loudly instead of leaking a slice into event
                # functions, which only understand None or a tensor.
                assert env_ids is not None, (
                    "reset events require concrete env_ids, got None"
                )
                min_step_count = term_cfg.min_step_count_between_reset
                if min_step_count == 0:
                    self._reset_term_last_triggered_step_id[index][env_ids] = (
                        global_env_step_count
                    )
                    self._reset_term_last_triggered_once[index][env_ids] = True
                    term_cfg.func(self._env, env_ids, **term_cfg.params)
                else:
                    last_triggered_step = self._reset_term_last_triggered_step_id[
                        index
                    ][env_ids]
                    triggered_at_least_once = self._reset_term_last_triggered_once[
                        index
                    ][env_ids]
                    steps_since_triggered = global_env_step_count - last_triggered_step
                    valid_trigger = steps_since_triggered >= min_step_count
                    valid_trigger |= (
                        last_triggered_step == 0
                    ) & ~triggered_at_least_once
                    if isinstance(env_ids, torch.Tensor):
                        valid_env_ids = env_ids[valid_trigger]
                    else:
                        valid_env_ids = valid_trigger.nonzero().flatten()
                    if len(valid_env_ids) > 0:
                        self._reset_term_last_triggered_once[index][valid_env_ids] = (
                            True
                        )
                        self._reset_term_last_triggered_step_id[index][
                            valid_env_ids
                        ] = global_env_step_count
                        term_cfg.func(self._env, valid_env_ids, **term_cfg.params)
            else:
                term_cfg.func(self._env, env_ids, **term_cfg.params)

            # No MuJoCo set_const pass exists in the flight backend.

    def debug_vis(self, visualizer: DebugVisualizer) -> None:
        """Delegate debug visualization to class-based event terms."""
        for mode_cfgs in self._mode_class_term_cfgs.values():
            for term_cfg in mode_cfgs:
                if hasattr(term_cfg.func, "debug_vis"):
                    term_cfg.func.debug_vis(visualizer)

    def _prepare_terms(self) -> None:
        self._interval_term_time_left: list[torch.Tensor] = list()
        self._reset_term_last_triggered_step_id: list[torch.Tensor] = list()
        self._reset_term_last_triggered_once: list[torch.Tensor] = list()

        for term_name, term_cfg in self.cfg.items():
            term_cfg: EventTermCfg | None
            if term_cfg is None:
                print(f"term: {term_name} set to None, skipping...")
                continue
            self._timer_streams[id(term_cfg)] = crc32(f"event/{term_name}".encode())
            self._resolve_common_term_cfg(term_name, term_cfg)
            if term_cfg.mode not in self._mode_term_names:
                self._mode_term_names[term_cfg.mode] = list()
                self._mode_term_cfgs[term_cfg.mode] = list()
                self._mode_class_term_cfgs[term_cfg.mode] = list()
            self._mode_term_names[term_cfg.mode].append(term_name)
            self._mode_term_cfgs[term_cfg.mode].append(term_cfg)
            if hasattr(term_cfg.func, "reset") and callable(term_cfg.func.reset):
                self._mode_class_term_cfgs[term_cfg.mode].append(term_cfg)
            if term_cfg.mode == "interval":
                if term_cfg.interval_range_s is None:
                    raise ValueError(
                        f"Event term '{term_name}' has mode 'interval' but 'interval_range_s' is not specified."
                    )
                if term_cfg.is_global_time:
                    lower, upper = term_cfg.interval_range_s
                    time_left = (
                        self._sample_timer(term_cfg, 1) * (upper - lower) + lower
                    )
                    self._interval_term_time_left.append(time_left)
                else:
                    lower, upper = term_cfg.interval_range_s
                    time_left = (
                        self._sample_timer(term_cfg, self.num_envs) * (upper - lower)
                        + lower
                    )
                    self._interval_term_time_left.append(time_left)
            elif term_cfg.mode == "reset":
                step_count = torch.zeros(
                    self.num_envs, device=self.device, dtype=torch.int32
                )
                self._reset_term_last_triggered_step_id.append(step_count)
                no_trigger = torch.zeros(
                    self.num_envs, device=self.device, dtype=torch.bool
                )
                self._reset_term_last_triggered_once.append(no_trigger)

            func = term_cfg.func
            if hasattr(func, "model_fields"):
                raise ValueError(
                    "MuJoCo model_fields events require a flight-specific parameter term."
                )

    def _sample_timer(self, cfg, size, env_ids=None):
        stream = self._timer_streams[id(cfg)]
        if cfg.is_global_time:
            identity = torch.zeros(1, dtype=torch.long, device=self.device)
            random = CounterRandom(self._env.runtime.random.seed, identity)
            return random.uniform(
                torch.full_like(identity, self._env.common_step_counter),
                1,
                stream=stream,
            )[:, 0]
        with sampling_scope(self._env, stream, env_ids):
            return uniform((size,), device=self.device)
