"""Basic-control terminations; relocated without numerical changes (ENV-017)."""

from .observations import observation


def altitude_limit(env, threshold_ft=1000.0):
    return observation(env)[:, -2].abs() > threshold_ft
