"""Basic-control commands; relocated without numerical changes (ENV-017)."""

from dataclasses import dataclass

import torch
from jsbsim_torch.sim import CounterRandom

from jsblab.managers import CommandTerm, CommandTermCfg


@dataclass(kw_only=True)
class FlightTrackCommandCfg(CommandTermCfg):
    altitude_ft: float = 5000.0
    target_track_deg: float = 270.0
    random_turn: bool = False
    stream: int = 12

    def build(self, env):
        return FlightTrackCommand(self, env)


class FlightTrackCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._command = torch.zeros(
            (env.num_envs, 2), device=env.device, dtype=env.dtype
        )
        self._command[:, 0] = cfg.altitude_ft
        self._command[:, 1] = cfg.target_track_deg

    @property
    def command(self):
        return self._command

    def _update_metrics(self):
        pass

    def _update_command(self, env_ids):
        pass

    def _resample_command(self, env_ids):
        if self.cfg.random_turn:
            runtime = self._env.runtime
            random = CounterRandom(
                runtime.random.seed, runtime.random.identities[env_ids]
            )
            self._command[env_ids, 1] = (
                random.uniform(
                    self.command_counter[env_ids],
                    1,
                    stream=self.cfg.stream,
                    episode=runtime.episodes[env_ids],
                    dtype=self._env.dtype,
                )[:, 0]
                * 360
            )
        else:
            self._command[env_ids, 1] = self.cfg.target_track_deg
