"""Batched DC motor torque-speed saturation retained from mjlab.

Source: actuator/dc_actuator.py. MuJoCo actuator bindings are excluded.
"""

from __future__ import annotations

import torch


def dc_motor_clip(
    effort: torch.Tensor,
    saturation_effort: torch.Tensor,
    velocity_limit: torch.Tensor,
    force_limit: torch.Tensor,
    vel: torch.Tensor,
) -> torch.Tensor:
    """Clip effort to the DC motor torque-speed curve.

    Linear torque-speed curve: full saturation_effort at zero velocity falling to
    zero at velocity_limit, further bounded by the continuous force_limit.

    The corner velocity where the curve intersects force_limit is recomputed from
    force_limit every call rather than cached, allowing parameters to vary
    across environments and calls.
    """
    vel_at_effort_lim = velocity_limit * (1 + force_limit / saturation_effort)
    vel_clipped = torch.clamp(vel, min=-vel_at_effort_lim, max=vel_at_effort_lim)
    torque_speed_top = saturation_effort * (1.0 - vel_clipped / velocity_limit)
    torque_speed_bottom = saturation_effort * (-1.0 - vel_clipped / velocity_limit)
    max_effort = torch.clamp(torque_speed_top, max=force_limit)
    min_effort = torch.clamp(torque_speed_bottom, min=-force_limit)
    return torch.clamp(effort, min=min_effort, max=max_effort)
