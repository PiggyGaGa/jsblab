"""Aircraft-independent altitude/ground-track configuration (ENV-016/017)."""

from jsblab.envs import ManagerBasedRlEnvCfg
from jsblab.envs.mdp.flight_actions import NamedControlActionCfg
from jsblab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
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
