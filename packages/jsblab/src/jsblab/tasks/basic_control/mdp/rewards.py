# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
"""Shared tracking scores and flight recovery rates (ENV-017/021)."""

from .observations import cruise_observation, observation


def standard_track_reward(observation):
    altitude, track = observation[:, -2:].abs().unbind(-1)
    return (150 / (150 + altitude) + 8 / (8 + track)) * 0.5


def reward(env):
    return standard_track_reward(observation(env))


def cruise_tracking(env, column, scale):
    """Retain the long-range tracking incentive for each signed error."""
    error = cruise_observation(env)[:, column]
    return scale / (scale + error.abs())


def joint_tracking(env, command_name, columns, scales):
    """Worst tracking score across configured physical error channels."""
    sample = env.command_manager.get_term(command_name).flight_sample()
    tolerance = sample.new_tensor(scales)
    scores = tolerance / (tolerance + sample[:, columns].abs())
    return scores.amin(dim=-1)


def recovery_rate(env, error_column, rate_column, gain, limit, std):
    """Adapt mjlab velocity tracking to a bounded flight recovery rate."""
    sample = cruise_observation(env)
    desired = (-gain * sample[:, error_column]).clamp(-limit, limit)
    return (-((sample[:, rate_column] - desired) / std).square()).exp()
