# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
"""Independent event sampling helpers retained from mjlab.

Callbacks writing MuJoCo articulated state or force buffers are excluded.
Flight resets and external loads use native runtime hooks.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from jsbsim_torch.math.rotation import from_euler, inverse_rotate, to_euler

from jsblab.utils.lab_api.math import sample_uniform

if TYPE_CHECKING:
    from jsblab.envs import ManagerBasedRlEnv

_SE3_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


def reset_flight_state_uniform(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]],
    speed_scale_range: tuple[float, float] = (1.0, 1.0),
    stream: int = 13,
    climb_offset_range_m_s: tuple[float, float] | None = None,
) -> None:
    """Perturb the selected constructor states on reset (ENV-018).

    Adapt mjlab envs/mdp/events.py::reset_root_state_uniform to the native
    reset candidate. XYZ offsets are local NED metres. Add roll/pitch/yaw
    in navigation Euler coordinates (rad) so yaw changes heading even when
    trimmed nose-up. Scale body velocity before adding any positive-up
    climb velocity perturbation in navigation coordinates.
    """
    unknown = pose_range.keys() - set(_SE3_KEYS)
    if unknown:
        raise ValueError(f"Unknown flight pose keys: {sorted(unknown)}")
    bounds = [pose_range.get(key, (0.0, 0.0)) for key in _SE3_KEYS]
    bounds.append(speed_scale_range)
    if climb_offset_range_m_s is not None:
        bounds.append(climb_offset_range_m_s)
    if any(
        not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi) for lo, hi in bounds
    ):
        raise ValueError("Flight reset ranges must be finite and ordered")
    if speed_scale_range[0] <= 0:
        raise ValueError("Flight speed scales must be positive")

    # Both tensors already follow env_ids, including reordered partial resets.
    state = env.reset_state
    samples = env.reset_uniform(len(bounds), stream=stream)
    lower, upper = samples.new_tensor(bounds).unbind(-1)
    offsets = torch.lerp(lower, upper, samples)
    state.position_ned.add_(offsets[:, :3])
    if any(key in pose_range for key in _SE3_KEYS[3:]):
        state.quaternion.copy_(from_euler(to_euler(state.quaternion) + offsets[:, 3:6]))
    state.velocity_body.mul_(offsets[:, 6:7])
    if climb_offset_range_m_s is not None:
        delta_ned = torch.zeros_like(state.velocity_body)
        delta_ned[:, 2] = -offsets[:, 7]
        state.velocity_body.add_(inverse_rotate(state.quaternion, delta_ned))


def _sample_se3_range(
    range_dict: dict[str, tuple[float, float]] | None,
    shape: tuple[int, ...],
    device: str,
) -> torch.Tensor:
    """Sample uniform ``[x, y, z, roll, pitch, yaw]`` offsets.

    ``range_dict`` maps any subset of those keys to ``(min, max)`` ranges; missing
    keys default to ``(0.0, 0.0)`` (no offset). ``None`` is treated as empty. The
    returned tensor has the requested ``shape`` whose last dimension must be 6.
    """
    range_dict = range_dict or {}
    range_list = [range_dict.get(key, (0.0, 0.0)) for key in _SE3_KEYS]
    ranges = torch.tensor(range_list, device=device)
    return sample_uniform(ranges[:, 0], ranges[:, 1], shape, device=device)


def resolve_env_ids(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor | None
) -> torch.Tensor:
    """Return ``env_ids`` unchanged, or all environment indices if ``None``.

    Event functions receive ``env_ids=None`` to mean "all environments" (a full
    reset, or a global-time interval term). This normalizes that sentinel to a
    concrete index tensor so the function body can assume a real ``torch.Tensor``.
    """
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    return env_ids
