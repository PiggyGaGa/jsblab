# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted by jsblab from mjlab/managers/manager_base.py.

from __future__ import annotations

import abc
import inspect
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from jsblab.envs import ManagerBasedRlEnv


@dataclass
class ManagerTermBaseCfg:
    """Configure a function or a callable class constructed with (cfg, env)."""

    func: Any
    params: dict[str, Any] = field(default_factory=dict)


class ManagerBase(abc.ABC):
    """Common preparation and tensor checks for task managers."""

    def __init__(self, env: ManagerBasedRlEnv):
        self._env = env
        self._prepare_terms()

    @property
    def num_envs(self) -> int:
        return self._env.num_envs

    @property
    def device(self) -> torch.device:
        return self._env.device

    @property
    @abc.abstractmethod
    def active_terms(self) -> list[str] | dict[str, list[str]]:
        raise NotImplementedError

    @abc.abstractmethod
    def _prepare_terms(self) -> None:
        raise NotImplementedError

    def _resolve_common_term_cfg(self, term_cfg: ManagerTermBaseCfg) -> None:
        if inspect.isclass(term_cfg.func):
            term_cfg.func = term_cfg.func(cfg=term_cfg, env=self._env)

    def _check_term_tensor(
        self,
        term_name: str,
        value: torch.Tensor,
        shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> None:
        if not isinstance(value, torch.Tensor) or (
            value.shape != shape or value.device != self.device or value.dtype != dtype
        ):
            raise ValueError(
                f"{type(self).__name__} term {term_name!r} must return a "
                f"{dtype} tensor of shape {shape} on {self.device}."
            )

    @staticmethod
    def _reset_terms(
        terms: Iterable[ManagerTermBaseCfg], env_ids: torch.Tensor,
    ) -> None:
        for term_cfg in terms:
            reset = getattr(term_cfg.func, "reset", None)
            if callable(reset):
                reset(env_ids=env_ids)
