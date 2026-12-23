"""Pitch, heading and true-airspeed command tracking (CTL-003)."""

import math
from dataclasses import dataclass

import torch
from jsbsim_torch.math.rotation import to_euler
from jsbsim_torch.math.units import FT_TO_M
from jsbsim_torch.sim import CounterRandom

from jsblab.managers import CommandTerm, CommandTermCfg

from .observations import track_error_deg

PITCH_ERROR = 9
HEADING_ERROR = 10
SPEED_ERROR = 12


def control_observation_from_state(state, speed, command):
    """Build the control policy's physical input from any pitch/heading/TAS source."""
    euler = to_euler(state.quaternion)
    pitch, heading, airspeed = command.unbind(-1)
    actual_heading = torch.rad2deg(euler[:, 2]).remainder(360.0)
    feedback = torch.stack(
        (
            euler[:, 1] - pitch,
            track_error_deg(actual_heading, heading),
            speed,
            speed - airspeed,
        ),
        dim=-1,
    )
    return torch.cat(
        (
            -state.position_ned[:, 2:3] / FT_TO_M,
            euler[:, (1, 0)],
            state.velocity_body / FT_TO_M,
            state.omega_body,
            feedback,
        ),
        dim=-1,
    )


@dataclass(kw_only=True)
class AttitudeControlCommandCfg(CommandTermCfg):
    pitch_rad: tuple[float, float]
    heading_deg: tuple[float, float]
    airspeed_m_s: tuple[float, float]
    stream: int = 81

    def build(self, env):
        bounds = (self.pitch_rad, self.heading_deg, self.airspeed_m_s)
        if any(
            not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi)
            for lo, hi in bounds
        ):
            raise ValueError(
                "Flight-control command bounds must be finite and ordered."
            )
        if not -math.pi / 2 < self.pitch_rad[0] <= self.pitch_rad[1] < math.pi / 2:
            raise ValueError("Pitch commands must avoid the Euler-angle singularity.")
        if self.airspeed_m_s[0] <= 0:
            raise ValueError("Airspeed commands must be positive.")
        return AttitudeControlCommand(self, env)


class AttitudeControlCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._command = torch.zeros(
            (env.num_envs, 3), device=env.device, dtype=env.dtype
        )
        self._lower, self._upper = self._command.new_tensor(
            (cfg.pitch_rad, cfg.heading_deg, cfg.airspeed_m_s)
        ).unbind(-1)
        self._sample = None
        self._step = None

    @property
    def command(self):
        return self._command

    def _update_metrics(self):
        pass

    def _update_command(self, env_ids):
        pass

    def _resample_command(self, env_ids):
        runtime = self._env.runtime
        random = CounterRandom(runtime.random.seed, runtime.random.identities[env_ids])
        values = random.uniform(
            self.command_counter[env_ids],
            3,
            stream=self.cfg.stream,
            episode=runtime.episodes[env_ids],
            dtype=self._env.dtype,
        )
        self._command[env_ids] = torch.lerp(self._lower, self._upper, values)
        self._command[env_ids, 1] = self._command[env_ids, 1].remainder(360.0)
        self._sample = None

    def flight_sample(self):
        env = self._env
        if self._sample is not None and self._step == env.common_step_counter:
            return self._sample
        self._sample = control_observation_from_state(
            env.read_state(), env.runtime.sample_environment().air.speed, self.command
        )
        self._step = env.common_step_counter
        return self._sample


def control_observation(env):
    return env.command_manager.get_term("control").flight_sample()


def control_tracking(env, column, scale):
    error = control_observation(env)[:, column]
    return scale / (scale + error.abs())
