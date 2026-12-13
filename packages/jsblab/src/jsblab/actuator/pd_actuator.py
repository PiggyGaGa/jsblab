"""Batched PD torque law retained from mjlab actuator/pd_actuator.py.

MuJoCo actuator construction and joint state bindings are excluded.
"""

from __future__ import annotations

import torch

from jsblab.actuator.actuator import ActuatorCmd


def pd_torque(
    stiffness: torch.Tensor, damping: torch.Tensor, cmd: ActuatorCmd
) -> torch.Tensor:
    """Ideal PD control torque, unclamped.

    kp * (pos_target - pos) + kd * (vel_target - vel) + effort_target. Shared by
    the ideal PD and DC motor control laws so the PD sum lives in one place.
    """
    torque = stiffness * (cmd.position_target - cmd.pos)
    torque += damping * (cmd.velocity_target - cmd.vel)
    torque += cmd.effort_target
    return torque
