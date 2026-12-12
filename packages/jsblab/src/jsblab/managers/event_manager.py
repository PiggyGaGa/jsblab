# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted by jsblab from mjlab/managers/event_manager.py.

"""Prepare reproducible reset states before committing them to the runtime."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from jsbsim_torch import FlightState
from jsbsim_torch.sim import CounterRandom

from jsblab.managers.manager_base import ManagerBase

if TYPE_CHECKING:
    from jsblab.envs import ManagerBasedRlEnv


@dataclass(frozen=True)
class ResetContext:
    """A private-to-the-reset state candidate and the selected episode keys."""

    state: FlightState
    env_ids: torch.Tensor
    episode: torch.Tensor
    stream: int
    random: CounterRandom

    def uniform(self, width: int, *, counter: int = 0) -> torch.Tensor:
        """Sample by identity, episode, stream and explicit draw counter."""
        return self.random.uniform(
            torch.full_like(self.episode, counter),
            width,
            stream=self.stream,
            episode=self.episode,
            dtype=self.state.data.dtype,
        )


@dataclass(frozen=True, kw_only=True)
class EventTermCfg:
    """A reset hook that mutates only the supplied state candidate."""

    func: Callable[[ResetContext], None]
    stream: int


class EventManager(ManagerBase):
    """Dispatch reset events in declared order on selected environments."""

    def __init__(self, cfg: dict[str, EventTermCfg], env: ManagerBasedRlEnv):
        self.cfg = cfg.copy()
        super().__init__(env=env)

    @property
    def active_terms(self) -> list[str]:
        return list(self.cfg)

    def prepare_reset(
        self, env_ids: torch.Tensor, *, advance_random: bool
    ) -> FlightState | None:
        if not self.cfg:
            return None

        runtime = self._env.runtime
        state = runtime.simulation.read_initial_state(env_ids)
        episode = runtime.episodes[env_ids] + int(advance_random)
        random = CounterRandom(runtime.random.seed, runtime.random.identities[env_ids])
        for term in self.cfg.values():
            context = ResetContext(
                state, env_ids.clone(), episode.clone(), term.stream, random
            )
            term.func(context)
        return state

    def _prepare_terms(self) -> None:
        seen = set()
        for name, term in self.cfg.items():
            if type(term.stream) is not int or not 0 <= term.stream < (1 << 32):
                raise ValueError(f"Reset event {name!r} requires a uint32 stream ID.")
            if term.stream in seen:
                raise ValueError(f"Reset event {name!r} reuses stream {term.stream}.")
            if not callable(term.func):
                raise TypeError(f"Reset event {name!r} requires a callable.")
            seen.add(term.stream)
