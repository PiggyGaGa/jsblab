"""Preserved C172P PPO configuration (ENV-017)."""

from jsblab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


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


def conditioned_control_rl_cfg(experiment_name, *, observation_std):
    """Conservative PPO startup for the four-channel flight-control tasks."""
    cfg = track_rl_cfg(experiment_name)
    cfg.initial_observation_std = {"actor": observation_std}
    # Use the same clipped raw actions for the environment and action-rate
    # rewards. PPO still retains its sampled actions and log probabilities.
    cfg.clip_actions = 1.0
    cfg.actor.distribution_cfg = {
        "class_name": "GaussianDistribution",
        "init_std": 0.10,
        "std_range": (0.02, 0.25),
    }
    return cfg


# Physical observation units and ordering follow the shared task observations.
CONTROL_OBSERVATION_STD = (
    1000.0,
    0.10,
    0.25,
    40.0,
    15.0,
    15.0,
    0.5,
    0.5,
    0.5,
    0.10,
    45.0,
    10.0,
    5.0,
)
CRUISE_OBSERVATION_STD = (
    1000.0,
    0.10,
    0.25,
    40.0,
    15.0,
    15.0,
    0.5,
    0.5,
    0.5,
    150.0,
    45.0,
    10.0,
    5.0,
    3.0,
    8.0,
)
