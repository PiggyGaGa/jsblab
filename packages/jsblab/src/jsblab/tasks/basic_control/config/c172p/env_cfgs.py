"""C172P example data over the shared basic-control configuration (ENV-016)."""

from jsblab.entity import PistonAircraftCfg
from jsblab.tasks.basic_control.basic_control_env_cfg import track_env_cfg


def c172p_cfg(*, random_turn=False, trimmed=False):
    import math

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
    )
