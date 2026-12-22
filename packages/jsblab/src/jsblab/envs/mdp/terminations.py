"""Shared episode timeout term retained from mjlab.

Flight state/fault terminations are owned by the native environment and flight
tasks; callbacks reading the removed MuJoCo EntityData are excluded.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from jsblab.envs import ManagerBasedRlEnv


def time_out(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Flag rows that have reached their configured episode limit."""
    limit = env.max_episode_length
    if limit is None:
        return torch.zeros_like(env.episode_length_buf, dtype=torch.bool)
    return env.episode_length_buf >= limit
