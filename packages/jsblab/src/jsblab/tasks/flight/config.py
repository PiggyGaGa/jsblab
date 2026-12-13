"""Registered example data; common training and environment code is aircraft-independent."""

from jsblab.entity import PistonAircraftCfg
from jsblab.envs import ManagerBasedRlEnvCfg
from jsblab.envs.mdp.flight_actions import NamedControlActionCfg
from jsblab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from jsblab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from jsblab.scene import SceneCfg
from jsblab.sim import SimulationCfg

from . import mdp


def track_env_cfg(entity, *, random_turn=False):
    controls = ("fcs/aileron-cmd-norm", "fcs/elevator-cmd-norm", "fcs/rudder-cmd-norm")
    return ManagerBasedRlEnvCfg(
        decimation=12,
        scene=SceneCfg(entities={"aircraft": entity}),
        sim=SimulationCfg(dt=1 / 60),
        episode_length_s=299 * 0.2,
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
        terminations={"altitude_limit": TerminationTermCfg(func=mdp.altitude_limit)},
        is_finite_horizon=True,
        scale_rewards_by_dt=False,
    )


def c172p_cfg(*, random_turn=False):
    import math

    from jsbsim_torch.math.units import FT_TO_M

    return track_env_cfg(
        PistonAircraftCfg(
            aircraft="c172p",
            position_ned=(0.0, 0.0, -5000 * FT_TO_M),
            velocity_body=(202.536 * FT_TO_M, 0.0, 0.0),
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


def track_rl_cfg(experiment_name):
    return RslRlOnPolicyRunnerCfg(
        experiment_name=experiment_name,
        logger="tensorboard",
        upload_model=False,
        wandb_project="jsblab",
        obs_groups={"actor": ("actor",), "critic": ("actor",)},
        actor=RslRlModelCfg(
            hidden_dims=(64, 64),
            obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.35},
        ),
        critic=RslRlModelCfg(hidden_dims=(64, 64), obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(
            class_name="jsblab.rl:FinalObservationPPO",
            num_learning_epochs=4,
            learning_rate=3e-4,
            entropy_coef=0.002,
        ),
    )
