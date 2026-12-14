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
