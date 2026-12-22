"""Basic-control setpoints and cruise feedback (ENV-017/021)."""

import math
from dataclasses import dataclass

import torch
from jsbsim_torch.math.rotation import rotate
from jsbsim_torch.sim import CounterRandom

from jsblab.managers import CommandTerm, CommandTermCfg

from .observations import TRACK_ERROR, track_error_deg, track_observation


@dataclass(kw_only=True)
class FlightTrackCommandCfg(CommandTermCfg):
    altitude_ft: float = 5000.0
    """Height above the local NED origin in feet, positive upward."""
    target_track_deg: float = 270.0
    """Direction of horizontal ground velocity, clockwise from NED north in degrees."""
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


@dataclass(kw_only=True)
class CruiseCommandCfg(FlightTrackCommandCfg):
    """Add true airspeed to the altitude and ground-track reference."""

    airspeed_m_s: float

    def build(self, env):
        if not math.isfinite(self.airspeed_m_s) or self.airspeed_m_s <= 0:
            raise ValueError("The commanded true airspeed must be positive and finite.")
        return CruiseCommand(self, env)


class CruiseCommand(FlightTrackCommand):
    """Share a single flight sample across the reward and observation terms."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        speed = self._command.new_full((env.num_envs, 1), cfg.airspeed_m_s)
        self._command = torch.cat((self._command, speed), dim=1)
        self._track = speed.new_zeros(env.num_envs)
        self._rate = torch.zeros_like(self._track)
        self._step = None
        self._sample = None

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # A partial reset may change the state without advancing the global clock.
        self._sample = None

    def flight_sample(self):
        env = self._env
        if self._sample is not None and self._step == env.common_step_counter:
            return self._sample
        state = env.read_state()
        altitude, target, speed = self.command.unbind(-1)
        ground = rotate(state.quaternion, state.velocity_body)
        base = track_observation(state, altitude, target, ground=ground)
        # Differentiate the actual course, never the command or a wrapped error.
        track = base[:, TRACK_ERROR] + target
        if self._step != env.common_step_counter:
            self._rate = track_error_deg(track, self._track) / env.step_dt
        self._rate = torch.where(env.episode_length_buf == 0, 0.0, self._rate)
        self._track = track
        self._step = env.common_step_counter
        climb = -ground[:, 2]
        airspeed = env.runtime.sample_environment().air.speed
        extra = torch.stack((airspeed, airspeed - speed, climb, self._rate), dim=-1)
        self._sample = torch.cat((base, extra), dim=-1)
        return self._sample
