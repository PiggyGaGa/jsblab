"""Flight-specific state and command terms over the copied manager interfaces."""

import math
from dataclasses import dataclass

import torch
from jsbsim_torch.math.rotation import from_euler, rotate, to_euler
from jsbsim_torch.math.units import FT_TO_M
from jsbsim_torch.sim import CounterRandom

from jsblab.managers import CommandTerm, CommandTermCfg, RecorderTerm


def track_error_deg(track_deg, target_deg):
    error = (track_deg - target_deg + 180).remainder(360) - 180
    return torch.where(error == -180, 180, error)


def track_observation(state, altitude_ft, target_deg):
    altitude = -state.position_ned[:, 2] / FT_TO_M
    euler = to_euler(state.quaternion)
    ground = rotate(state.quaternion, state.velocity_body)
    track = torch.rad2deg(torch.atan2(ground[:, 1], ground[:, 0])).remainder(360)
    altitude_error = altitude - altitude_ft
    return torch.cat(
        (
            altitude[:, None],
            euler[:, (1, 0)],
            state.velocity_body / FT_TO_M,
            state.omega_body,
            altitude_error[:, None],
            track_error_deg(track, target_deg)[:, None],
        ),
        dim=-1,
    )


def standard_track_reward(observation):
    altitude, track = observation[:, -2:].abs().unbind(-1)
    return (150 / (150 + altitude) + 8 / (8 + track)) * 0.5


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


def observation(env):
    command = env.command_manager.get_command("track")
    return track_observation(env.read_state(), command[:, 0], command[:, 1])


def reward(env):
    return standard_track_reward(observation(env))


def altitude_limit(env, threshold_ft=1000.0):
    return observation(env)[:, -2].abs() > threshold_ft


def randomize_heading(env, env_ids, stream=11):
    state = env.reset_state
    angles = torch.zeros_like(state.velocity_body)
    angles[:, 2] = env.reset_uniform(1, stream=stream)[:, 0] * (2 * math.pi)
    state.quaternion[:] = from_euler(angles)


class FlightEvaluationRecorder(RecorderTerm):
    """Flight acceptance metrics using the copied recorder lifecycle."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.totals = torch.zeros(4, dtype=torch.float64, device=env.device)
        self.transitions = 0

    def record_post_step(self):
        extras = self._env.extras
        altitude, track = extras["final_obs"]["actor"][:, -2:].abs().unbind(-1)
        self.totals += torch.stack(
            (
                altitude.sum(),
                track.sum(),
                ((altitude <= 150) & (track <= 8)).sum(),
                extras["termination_terms"]
                .get("altitude_limit", torch.zeros_like(altitude, dtype=torch.bool))
                .sum(),
            )
        )
        self.transitions += self.num_envs

    def summary(self):
        altitude, track, inside, terminated = self.totals.tolist()
        denominator = max(1, self.transitions)
        return {
            "mean_absolute_altitude_error_ft": altitude / denominator,
            "mean_absolute_track_error_deg": track / denominator,
            "fraction_within_150_ft_and_8_deg": inside / denominator,
            "altitude_terminations": int(terminated),
        }
