"""C172P example data over the shared basic-control configuration (ENV-016)."""

import math

from jsblab.entity import PistonAircraftCfg
from jsblab.envs.mdp.events import reset_flight_state_uniform
from jsblab.managers import EventTermCfg, TerminationTermCfg
from jsblab.tasks.basic_control.basic_control_env_cfg import (
    configure_cruise,
    track_env_cfg,
)


def c172p_cfg(
    *,
    play=False,
    random_turn=False,
    trimmed=False,
    episode_length_s: float | None = None,
    terminations: dict[str, TerminationTermCfg] | None = None,
):
    from jsbsim_torch.math.units import FT_TO_M
    from jsbsim_torch.models import LevelTrimConfig

    return track_env_cfg(
        PistonAircraftCfg(
            aircraft="c172p",
            position_ned=(0.0, 0.0, -5000 * FT_TO_M),
            velocity_body=(50.0 if trimmed else 202.536 * FT_TO_M, 0.0, 0.0),
            trim=LevelTrimConfig() if trimmed else None,
            euler_rad=(0.0, 0.0, math.radians(270)),
            initial_rpm=2400,
            locked_surfaces={"fcs/flap-pos-deg": 0.0},
            controls={
                "throttle": 0.8,
                "mixture": 0.8,
                "fcs/roll-trim-cmd-norm": 0.0,
                "fcs/pitch-trim-cmd-norm": 0.0,
                "fcs/yaw-trim-cmd-norm": 0.0,
            },
        ),
        random_turn=random_turn,
        play=play,
        episode_length_s=episode_length_s,
        terminations=terminations,
    )


def randomized_start_cfg(
    *,
    play=False,
    episode_length_s: float | None = None,
    terminations: dict[str, TerminationTermCfg] | None = None,
):
    """Recovery around the same trim and fixed command as the trim baseline."""
    cfg = c172p_cfg(
        trimmed=True,
        play=play,
        episode_length_s=episode_length_s,
        terminations=terminations,
    )
    cfg.events["flight_start"] = EventTermCfg(
        func=reset_flight_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "z": (-30.0, 30.0),
                "roll": (math.radians(-10), math.radians(10)),
                "pitch": (math.radians(-3), math.radians(3)),
                "yaw": (math.radians(-15), math.radians(15)),
            },
            "speed_scale_range": (0.96, 1.04),
        },
    )
    return cfg


def cruise_cfg(*, play=False, terminations=None):
    """Hold a trimmed cruise reference from perturbed airborne starts."""
    cfg = randomized_start_cfg(
        play=play, episode_length_s=None if play else 180.0, terminations=terminations
    )
    cfg.events["flight_start"].params["climb_offset_range_m_s"] = (-1.0, 1.0)
    aircraft = cfg.scene.entities["aircraft"]
    return configure_cruise(
        cfg, airspeed_m_s=aircraft.velocity_body[0], throttle=aircraft.trim.throttle
    )
