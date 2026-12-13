"""Flight scene bindings. Shared task/manager lifecycle remains in the environment."""

from dataclasses import dataclass, field

import torch

from jsblab.entity import Entity, EntityCfg


@dataclass
class SceneCfg:
    num_envs: int = 64
    entities: dict[str, EntityCfg] = field(default_factory=dict)


class Scene:
    def __init__(self, cfg, *, device, sim_cfg, decimation, seed, runtime=None):
        if cfg.num_envs < 1 or len(cfg.entities) != 1:
            raise ValueError(
                "The current backend supports one aircraft per environment and a positive batch."
            )
        self.cfg = cfg
        self.num_envs = cfg.num_envs
        self.device = torch.device(device)
        dtype = getattr(torch, sim_cfg.dtype)
        name, entity_cfg = next(iter(cfg.entities.items()))
        self.runtime = (
            runtime
            if runtime is not None
            else entity_cfg.build(
                cfg.num_envs,
                device,
                dtype,
                sim_cfg,
                decimation,
                seed,
            )
        )
        simulation = self.runtime.simulation
        if self.runtime.random.seed != seed:
            raise ValueError(
                "The supplied flight runtime differs from the configured seed."
            )
        if (
            simulation.num_envs != cfg.num_envs
            or simulation.device != self.device
            or simulation.dtype != dtype
            or simulation.config.decimation != decimation
            or simulation.config.dt != sim_cfg.dt
        ):
            raise ValueError(
                "The supplied flight runtime differs from the scene clock, batch, dtype or device."
            )
        self.entities = {name: Entity(entity_cfg, self.runtime)}
        self.sensors = {}
        self.env_origins = torch.zeros((cfg.num_envs, 3), device=device, dtype=dtype)

    def __getitem__(self, name):
        return self.entities[name]

    def reset(self, env_ids):
        for entity in self.entities.values():
            entity.reset(env_ids)

    @property
    def controls(self):
        return next(iter(self.entities.values())).controls
