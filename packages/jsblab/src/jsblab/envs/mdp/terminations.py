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
    """Terminate when the episode length exceeds its maximum."""
    return env.episode_length_buf >= env.max_episode_length
