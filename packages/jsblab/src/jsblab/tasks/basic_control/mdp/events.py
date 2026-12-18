"""Basic-control events; relocated without numerical changes (ENV-017)."""

import math

from jsbsim_torch.math.rotation import from_euler, to_euler


def randomize_heading(env, env_ids, stream=11):
    state = env.reset_state
    angles = to_euler(state.quaternion)
    angles[:, 2] = env.reset_uniform(1, stream=stream)[:, 0] * (2 * math.pi)
    state.quaternion[:] = from_euler(angles)
