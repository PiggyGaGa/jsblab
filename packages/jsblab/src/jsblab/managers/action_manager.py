# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted by jsblab from mjlab/managers/action_manager.py.

"""Route flat policy actions to the backend's named control layout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from jsblab.managers.manager_base import ManagerBase

if TYPE_CHECKING:
    from jsblab.envs import ManagerBasedRlEnv


ControlValue = float | tuple[float, ...]


@dataclass(frozen=True, kw_only=True)
class ActionTermCfg:
    """Apply an affine mapping and optional physical-unit bounds to one control."""

    scale: ControlValue = 1.0
    offset: ControlValue = 0.0
    clip: tuple[float, float] | None = None


@dataclass(frozen=True)
class _ActionTerm:
    policy_slice: slice
    control_slice: slice
    scale: torch.Tensor
    offset: torch.Tensor
    clip: tuple[float, float] | None


class ActionManager(ManagerBase):
    """Track raw inputs and assemble the held control vector for each step."""

    def __init__(
        self,
        cfg: dict[str, ActionTermCfg] | None,
        fixed_controls: dict[str, ControlValue],
        env: ManagerBasedRlEnv,
    ):
        self.cfg = None if cfg is None else cfg.copy()
        self._fixed_controls = fixed_controls
        super().__init__(env=env)
        self.action = torch.zeros(
            (self.num_envs, self.total_action_dim), device=self.device, dtype=env.dtype
        )
        self.prev_action = torch.zeros_like(self.action)
        self.processed_action = self._fixed.new_zeros(
            (self.num_envs, self._fixed.numel())
        )

    @property
    def active_terms(self) -> list[str]:
        if self.cfg is None:
            return [name for name, width in self._env.runtime.controls.specification if width]
        return list(self._terms)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.action = self.action.index_fill(0, env_ids, 0.0)
        self.prev_action = self.prev_action.index_fill(0, env_ids, 0.0)
        self.processed_action = self.processed_action.index_fill(0, env_ids, 0.0)

    def process_action(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute raw and held vectors before committing a step to history."""
        if (
            not isinstance(action, torch.Tensor)
            or action.shape != self.action.shape
            or action.device != self.device
            or action.dtype != self._env.dtype
        ):
            raise ValueError(
                f"Expected actions {tuple(self.action.shape)} with dtype "
                f"{self._env.dtype} on {self.device}."
            )

        raw = action.detach().clone()
        policy = raw
        clip = self._env.cfg.clip_actions
        if clip is not None:
            policy = torch.where(torch.isfinite(raw), raw.clamp(-clip, clip), raw)
        if self.cfg is None:
            return raw, policy

        processed = self._fixed.expand(self.num_envs, -1).clone()
        for term in self._terms.values():
            policy_term = policy[:, term.policy_slice]
            control = policy_term * term.scale + term.offset
            if term.clip is not None:
                control = torch.where(
                    torch.isfinite(control), control.clamp(*term.clip), control
                )
            # Preserve invalid policy inputs so the backend can quarantine the row.
            processed[:, term.control_slice] = torch.where(
                torch.isfinite(policy_term), control, policy_term
            )
        return raw, processed

    def commit(self, raw: torch.Tensor, processed: torch.Tensor) -> None:
        self.prev_action = self.action
        self.action = raw
        self.processed_action = processed

    def _control_value(self, name: str, value: ControlValue, width: int) -> torch.Tensor:
        result = torch.as_tensor(value, device=self.device, dtype=self._env.dtype)
        if result.shape not in ((), (width,)) or not bool(torch.isfinite(result).all()):
            raise ValueError(f"Control {name!r} requires a finite scalar or {width} values.")
        return result

    def _prepare_terms(self) -> None:
        layout = self._env.runtime.controls
        widths = {name: width for name, width in layout.specification if width}
        self._fixed = torch.zeros(
            layout.size, device=self.device, dtype=self._env.dtype
        )
        self._terms: dict[str, _ActionTerm] = {}
        if self.cfg is None:
            if self._fixed_controls:
                raise ValueError("Fixed controls require an explicit action mapping.")
            self.total_action_dim = layout.size
            return

        policy_names = set(self.cfg)
        fixed_names = set(self._fixed_controls)
        unknown = (policy_names | fixed_names) - widths.keys()
        missing = widths.keys() - (policy_names | fixed_names)
        overlap = policy_names & fixed_names
        if unknown or missing or overlap:
            raise ValueError(
                f"Invalid action mapping. Unknown {sorted(unknown)}, "
                f"missing {sorted(missing)}, overlapping {sorted(overlap)}."
            )
        for name, value in self._fixed_controls.items():
            self._fixed[layout.state_slice(name)] = self._control_value(
                name, value, widths[name]
            )

        offset = 0
        limit = torch.finfo(self._env.dtype).max
        for name, cfg in self.cfg.items():
            width = widths[name]
            if cfg.clip is not None:
                low, high = cfg.clip
                if not -limit <= low <= high <= limit:
                    raise ValueError(f"Invalid clip for control {name!r}.")
            self._terms[name] = _ActionTerm(
                slice(offset, offset + width),
                layout.state_slice(name),
                self._control_value(name, cfg.scale, width),
                self._control_value(name, cfg.offset, width),
                cfg.clip,
            )
            offset += width
        self.total_action_dim = offset
