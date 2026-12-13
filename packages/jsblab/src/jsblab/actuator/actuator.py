"""Shared batched actuator commands and delay for flight servo models.

Retained from mjlab actuator/actuator.py; MuJoCo transmission and entity
bindings are removed. These helpers do not attach actuators to the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from jsblab.utils.buffers import DelayBuffer


@dataclass
class ActuatorCmd:
    """High-level actuator command with targets and current state.

    Input to a control law that generates low-level effort signals.
    All tensors have shape (num_envs, num_targets), with consistent physical units.
    """

    position_target: torch.Tensor
    """Desired actuator positions or angles."""
    velocity_target: torch.Tensor
    """Desired actuator linear or angular velocities."""
    effort_target: torch.Tensor
    """Feedforward effort (torques or forces)."""
    pos: torch.Tensor
    """Current actuator positions or angles."""
    vel: torch.Tensor
    """Current actuator linear or angular velocities."""
    reset_env_ids: torch.Tensor | None = None
    """Environments being initialized after a reset, or None for a physics step.

  Tensors still contain the full batch. Stateful actuators must only backfill
  these rows, preserving other environments' history and update schedules.
  """


def delay_command(
    buffer: DelayBuffer,
    position_target: torch.Tensor,
    velocity_target: torch.Tensor,
    effort_target: torch.Tensor,
    env_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Delay the three command-target fields through one shared channel.

    Every target the policy issues (position, velocity, effort) travels the same
    command bus and incurs the same latency, so they are stacked and delayed
    together by a single DelayBuffer. Feedback (pos, vel) is never delayed.

    Args:
      buffer: The delay buffer to append to and read the delayed command from.
      position_target: Position targets, shape (num_envs, num_targets).
      velocity_target: Velocity targets, shape (num_envs, num_targets).
      effort_target: Feedforward effort targets, shape (num_envs, num_targets).
      env_ids: Reset environments to backfill without advancing time. None advances
        the full batch by one physics step.

    Returns:
      The delayed (position_target, velocity_target, effort_target) tuple.
    """
    stacked = torch.stack((position_target, velocity_target, effort_target), dim=-1)
    if env_ids is None:
        buffer.append(stacked)
        delayed = buffer.compute()
    else:
        buffer.backfill(stacked, env_ids)
        delayed = buffer.peek()
    return delayed[..., 0], delayed[..., 1], delayed[..., 2]
