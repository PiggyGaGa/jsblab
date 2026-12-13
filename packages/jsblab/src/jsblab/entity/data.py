"""Rigid-body velocity conversion retained from mjlab entity/data.py.

The articulated MuJoCo EntityData container is excluded. This pure tensor
helper preserves the original angular/linear velocity ordering and semantics.
"""

from __future__ import annotations

import torch


def compute_velocity_from_cvel(
    pos: torch.Tensor,
    subtree_com: torch.Tensor,
    cvel: torch.Tensor,
) -> torch.Tensor:
    """Convert cvel quantities to world-frame velocities."""
    lin_vel_c = cvel[..., 3:6]
    ang_vel_c = cvel[..., 0:3]
    offset = subtree_com - pos
    lin_vel_w = lin_vel_c - torch.cross(ang_vel_c, offset, dim=-1)
    ang_vel_w = ang_vel_c
    return torch.cat([lin_vel_w, ang_vel_w], dim=-1)
