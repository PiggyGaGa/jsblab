"""Basic-control observations; relocated without numerical changes (ENV-017)."""

import torch
from jsbsim_torch.math.rotation import rotate, to_euler
from jsbsim_torch.math.units import FT_TO_M


def track_error_deg(track_deg, target_deg):
    error = (track_deg - target_deg + 180).remainder(360) - 180
    return torch.where(error == -180, 180, error)


def track_observation(state, altitude_ft, target_deg):
    altitude = -state.position_ned[:, 2] / FT_TO_M
    euler = to_euler(state.quaternion)
    ground = rotate(state.quaternion, state.velocity_body)
    track = torch.rad2deg(torch.atan2(ground[:, 1], ground[:, 0])).remainder(360)
    altitude_error = altitude - altitude_ft
    return torch.cat(
        (
            altitude[:, None],
            euler[:, (1, 0)],
            state.velocity_body / FT_TO_M,
            state.omega_body,
            altitude_error[:, None],
            track_error_deg(track, target_deg)[:, None],
        ),
        dim=-1,
    )


def observation(env):
    command = env.command_manager.get_command("track")
    return track_observation(env.read_state(), command[:, 0], command[:, 1])
