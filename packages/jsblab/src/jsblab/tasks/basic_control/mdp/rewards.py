"""Basic-control rewards; relocated without numerical changes (ENV-017)."""

from .observations import observation


def standard_track_reward(observation):
    altitude, track = observation[:, -2:].abs().unbind(-1)
    return (150 / (150 + altitude) + 8 / (8 + track)) * 0.5


def reward(env):
    return standard_track_reward(observation(env))
