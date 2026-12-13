"""Independent event sampling helpers retained from mjlab.

Callbacks writing MuJoCo articulated state or force buffers are excluded.
Flight resets and external loads use native runtime hooks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from jsblab.utils.lab_api.math import sample_uniform

if TYPE_CHECKING:
    from jsblab.envs import ManagerBasedRlEnv

_SE3_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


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
