"""Shared action/command observations and sensor-binding references from mjlab.

Observation callbacks reading the removed articulated EntityData are excluded.
Sensor callbacks require a compatible optional rendering/sensing binding.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from jsblab.envs import ManagerBasedRlEnv
    from jsblab.sensor.raycast_sensor import RayCastSensor


def last_action(env: ManagerBasedRlEnv, action_name: str | None = None) -> torch.Tensor:
    if action_name is None:
        return env.action_manager.action
    return env.action_manager.get_term(action_name).raw_action


##
# Commands.
##


def generated_commands(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    assert command is not None
    return command


##
# Sensors.
##


def builtin_sensor(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Get observation from a built-in sensor by name."""
    from jsblab.sensor.builtin_sensor import BuiltinSensor

    sensor = env.scene[sensor_name]
    assert isinstance(sensor, BuiltinSensor)
    return sensor.data


def projected_gravity_from_sensor(
    env: ManagerBasedRlEnv, sensor_name: str
) -> torch.Tensor:
    """Projected gravity from a ``framezaxis`` up-vector sensor.

    The sensor must output the world Z-axis expressed in the sensor's frame
    (e.g. ``framezaxis`` with ``objtype=body objname=world`` and ``reftype=site``).
    Negating its output gives projected gravity only for gravity along world -Z.

    Uses the sensor's site frame, including IMU site pose randomization.
    """
    from jsblab.sensor.builtin_sensor import BuiltinSensor

    sensor = env.scene[sensor_name]
    assert isinstance(sensor, BuiltinSensor)
    return -sensor.data


def height_scan(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    offset: float = 0.0,
    miss_value: float | None = None,
) -> torch.Tensor:
    """Height scan from a raycast sensor.

    Returns the height of the sensor frame above each hit point.
    Supports multi-frame sensors: each ray uses its own frame's Z.

    Args:
      env: The environment.
      sensor_name: Name of a RayCastSensor in the scene.
      offset: Constant offset subtracted from heights.
      miss_value: Value to use for rays that miss (distance < 0).
        Defaults to the sensor's ``max_distance``.

    Returns:
      Tensor of shape [B, N] where N = num_frames * num_rays_per_frame.
      Rays are ordered frame-major (all rays for frame 0, then frame 1, etc.).
    """
    sensor: RayCastSensor = env.scene[sensor_name]
    if miss_value is None:
        miss_value = sensor.cfg.max_distance

    data = sensor.data
    F, N = sensor.num_frames, sensor.num_rays_per_frame
    B = data.distances.shape[0]

    # Each ray's height = its frame's Z - hit Z. For single-frame sensors (F=1) this
    # reduces to the original pos_w[:, 2] - hit_z broadcast.
    frame_z = data.frame_pos_w[:, :, 2:3]  # [B, F, 1]
    hit_z = data.hit_pos_w[..., 2].view(B, F, N)  # [B, F, N]
    heights = (frame_z - hit_z - offset).view(B, F * N)

    miss_mask = data.distances < 0
    return torch.where(miss_mask, torch.full_like(heights, miss_value), heights)
