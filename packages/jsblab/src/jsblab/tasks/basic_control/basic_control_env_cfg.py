"""Aircraft-independent altitude/ground-track configuration (ENV-016/017)."""

import math

from jsblab.analysis.evaluation import TrackingEvaluationRecorder
from jsblab.envs import ManagerBasedRlEnvCfg
from jsblab.envs.mdp.flight_actions import NamedControlActionCfg
from jsblab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RecorderTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from jsblab.scene import SceneCfg
from jsblab.sim import SimulationCfg

from . import mdp


def track_terminations(
    *, altitude_limit_ft: float = 1000.0
) -> dict[str, TerminationTermCfg]:
    """Build fresh task terms for one mode. The environment owns time and faults."""
    return {
        "altitude_limit": TerminationTermCfg(
            func=mdp.altitude_limit, params={"threshold_ft": altitude_limit_ft}
        )
    }


def track_env_cfg(
    entity,
    *,
    random_turn=False,
    play=False,
    episode_length_s: float | None = None,
    terminations: dict[str, TerminationTermCfg] | None = None,
):
    """Use the training horizon only for train mode unless explicitly overridden."""
    if not play and episode_length_s is None:
        episode_length_s = 299 * 0.2
    controls = ("fcs/aileron-cmd-norm", "fcs/elevator-cmd-norm", "fcs/rudder-cmd-norm")
    cfg = ManagerBasedRlEnvCfg(
        decimation=12,
        scene=SceneCfg(entities={"aircraft": entity}),
        sim=SimulationCfg(dt=1 / 60),
        episode_length_s=episode_length_s,
        observations={
            "actor": ObservationGroupCfg(
                terms={"flight": ObservationTermCfg(func=mdp.observation)}
            )
        },
        actions={
            "surfaces": NamedControlActionCfg(
                entity_name="aircraft", control_names=controls, clip={".*": (-1.0, 1.0)}
            )
        },
        commands={
            "track": mdp.FlightTrackCommandCfg(
                resampling_time_range=(1e9, 1e9), random_turn=random_turn
            )
        },
        events={"heading": EventTermCfg(func=mdp.randomize_heading, mode="reset")}
        if random_turn
        else {},
        rewards={"standard": RewardTermCfg(func=mdp.reward, weight=1.0)},
        terminations=track_terminations() if terminations is None else terminations,
        is_finite_horizon=True,
        scale_rewards_by_dt=False,
    )
    if play:
        cfg.scene.num_envs = 16
        cfg.recorders["evaluation"] = RecorderTermCfg(func=mdp.FlightEvaluationRecorder)

    # Names follow mdp.track_observation and FlightTrackCommand column order.
    altitude = "Altitude above NED origin"
    target_altitude = "Target altitude above NED origin"
    target_track = "Target ground track (clockwise from north)"
    cfg.viewer.signal_names = {
        "Targets/track": ((target_altitude, "ft"), (target_track, "deg")),
        "Observations/actor/flight": (
            (altitude, "ft"),
            ("Pitch", "rad"),
            ("Roll", "rad"),
            ("Body u", "ft/s"),
            ("Body v", "ft/s"),
            ("Body w", "ft/s"),
            ("Body p", "rad/s"),
            ("Body q", "rad/s"),
            ("Body r", "rad/s"),
            ("Altitude error", "ft"),
            ("Ground track error", "deg"),
        ),
    }
    cfg.viewer.signal_comparisons = {
        "Altitude": (
            f"Targets/{target_altitude}",
            f"Observations/{altitude}",
            "Observations/Altitude error",
        ),
        "Ground track": (
            f"Targets/{target_track}",
            "Position and velocity/Ground track",
            "Observations/Ground track error",
        ),
    }
    return cfg


def configure_attitude_control(
    cfg: ManagerBasedRlEnvCfg,
    *,
    command,
    envelope: dict,
    throttle: str = "throttle",
    pitch_tolerance_rad: float = math.radians(2.0),
    heading_tolerance_deg: float = 8.0,
    airspeed_tolerance_m_s: float = 3.0,
) -> ManagerBasedRlEnvCfg:
    """Reuse the base flight task and power action for pitch/heading/TAS tracking."""
    from jsblab.envs.mdp.rewards import action_rate_l2, is_terminated

    from .mdp.attitude_control import (
        HEADING_ERROR,
        PITCH_ERROR,
        SPEED_ERROR,
        control_observation,
        control_tracking,
    )
    from .mdp.rewards import joint_tracking
    from .mdp.terminations import flight_envelope

    cfg.commands = {"control": command}
    cfg.observations["actor"].terms["flight"].func = control_observation
    cfg.actions["power"] = NamedControlActionCfg(
        entity_name=cfg.actions["surfaces"].entity_name,
        control_names=(throttle,),
        use_default_offset=True,
        clip={".*": (0.0, 1.0)},
    )
    channels = {
        "pitch_rad": (PITCH_ERROR, pitch_tolerance_rad, 0.0),
        "heading_deg": (HEADING_ERROR, heading_tolerance_deg, 360.0),
        "airspeed_m_s": (SPEED_ERROR, airspeed_tolerance_m_s, 0.0),
    }
    cfg.rewards = {
        name: RewardTermCfg(
            func=control_tracking,
            weight=weight,
            params={"column": column, "scale": tolerance},
        )
        for (name, (column, tolerance, _)), weight in zip(
            channels.items(), (0.25, 0.25, 0.20), strict=True
        )
    }
    cfg.rewards["joint_tracking"] = RewardTermCfg(
        func=joint_tracking,
        weight=0.30,
        params={
            "command_name": "control",
            "columns": tuple(column for column, _, _ in channels.values()),
            "scales": tuple(tolerance for _, tolerance, _ in channels.values()),
        },
    )
    cfg.rewards["action_rate"] = RewardTermCfg(func=action_rate_l2, weight=-0.01)
    cfg.rewards["envelope_violation"] = RewardTermCfg(func=is_terminated, weight=-2.0)
    cfg.terminations = {
        "flight_envelope": TerminationTermCfg(
            func=flight_envelope, params={"command_name": "control", **envelope}
        )
    }
    cfg.viewer.signal_names = {
        "Targets/control": (
            ("Target pitch", "rad"),
            ("Target heading", "deg"),
            ("Target true airspeed", "m/s"),
        ),
        "Observations/actor/flight": (
            *cfg.viewer.signal_names["Observations/actor/flight"][:9],
            ("Pitch error", "rad"),
            ("Heading error", "deg"),
            ("True airspeed", "m/s"),
            ("Airspeed error", "m/s"),
        ),
    }
    cfg.viewer.signal_comparisons = {
        "Pitch": (
            "Targets/Target pitch",
            "Observations/Pitch",
            "Observations/Pitch error",
        ),
        "Heading": (
            "Targets/Target heading",
            "Attitude/Heading (nose)",
            "Observations/Heading error",
        ),
        "Airspeed": (
            "Targets/Target true airspeed",
            "Observations/True airspeed",
            "Observations/Airspeed error",
        ),
    }
    if "evaluation" in cfg.recorders:
        cfg.recorders["evaluation"] = RecorderTermCfg(
            func=TrackingEvaluationRecorder,
            params={"channels": channels, "window_s": 5.0, "stability_s": 20.0},
        )
    return cfg


def configure_cruise(
    cfg: ManagerBasedRlEnvCfg,
    *,
    airspeed_m_s: float,
    throttle: str = "throttle",
) -> ManagerBasedRlEnvCfg:
    """Extend a fresh altitude/track task with speed and rate feedback (ENV-021)."""
    from jsblab.envs.mdp.rewards import action_rate_l2

    from .mdp.commands import CruiseCommandCfg
    from .mdp.observations import (
        AIRSPEED_ERROR,
        ALTITUDE_ERROR,
        CLIMB_RATE,
        TRACK_ERROR,
        TRACK_RATE,
        cruise_observation,
    )
    from .mdp.rewards import cruise_tracking, recovery_rate

    command = cfg.commands["track"]
    cfg.commands["track"] = CruiseCommandCfg(
        altitude_ft=command.altitude_ft,
        target_track_deg=command.target_track_deg,
        random_turn=command.random_turn,
        stream=command.stream,
        resampling_time_range=command.resampling_time_range,
        airspeed_m_s=airspeed_m_s,
    )
    cfg.observations["actor"].terms["flight"].func = cruise_observation
    cfg.actions["power"] = NamedControlActionCfg(
        entity_name=cfg.actions["surfaces"].entity_name,
        control_names=(throttle,),
        use_default_offset=True,
        clip={".*": (0.0, 1.0)},
    )
    cfg.rewards = {
        "altitude": RewardTermCfg(
            func=cruise_tracking,
            weight=0.30,
            params={"column": ALTITUDE_ERROR, "scale": 150.0},
        ),
        "ground_track": RewardTermCfg(
            func=cruise_tracking,
            weight=0.30,
            params={"column": TRACK_ERROR, "scale": 8.0},
        ),
        "airspeed": RewardTermCfg(
            func=cruise_tracking,
            weight=0.16,
            params={"column": AIRSPEED_ERROR, "scale": 3.0},
        ),
        "climb_rate": RewardTermCfg(
            func=recovery_rate,
            weight=0.12,
            params={
                "error_column": ALTITUDE_ERROR,
                "rate_column": CLIMB_RATE,
                "gain": 0.02,
                "limit": 3.0,
                "std": 1.5,
            },
        ),
        "track_rate": RewardTermCfg(
            func=recovery_rate,
            weight=0.12,
            params={
                "error_column": TRACK_ERROR,
                "rate_column": TRACK_RATE,
                "gain": 0.15,
                "limit": 3.0,
                "std": 1.0,
            },
        ),
        "action_rate": RewardTermCfg(func=action_rate_l2, weight=-0.01),
    }
    names = cfg.viewer.signal_names
    names["Targets/track"] += (("Target true airspeed", "m/s"),)
    names["Observations/actor/flight"] += (
        ("True airspeed", "m/s"),
        ("Airspeed error", "m/s"),
        ("Climb rate", "m/s"),
        ("Ground track rate", "deg/s"),
    )
    cfg.viewer.signal_comparisons["Airspeed"] = (
        "Targets/Target true airspeed",
        "Observations/True airspeed",
        "Observations/Airspeed error",
    )
    if "evaluation" in cfg.recorders:
        cfg.recorders["evaluation"].params["airspeed_tolerance_m_s"] = 3.0
    return cfg


def configure_joint_cruise(cfg: ManagerBasedRlEnvCfg, *, envelope: dict):
    """Add simultaneous tracking and envelope protection to a fresh Cruise task."""
    from jsblab.envs.mdp.rewards import is_terminated

    from .mdp.observations import AIRSPEED_ERROR, ALTITUDE_ERROR, TRACK_ERROR
    from .mdp.rewards import joint_tracking
    from .mdp.terminations import flight_envelope

    joint_weight = 0.35
    for term in cfg.rewards.values():
        if term.weight > 0:
            term.weight *= 1.0 - joint_weight
    cfg.rewards["joint_tracking"] = RewardTermCfg(
        func=joint_tracking,
        weight=joint_weight,
        params={
            "command_name": "track",
            "columns": (ALTITUDE_ERROR, TRACK_ERROR, AIRSPEED_ERROR),
            "scales": (150.0, 8.0, 3.0),
        },
    )
    cfg.terminations["flight_envelope"] = TerminationTermCfg(
        func=flight_envelope, params={"command_name": "track", **envelope}
    )
    cfg.rewards["envelope_violation"] = RewardTermCfg(func=is_terminated, weight=-2.0)
    return cfg
