"""Batched cascaded proportional/derivative flight-control baseline.

The policy produces the same raw action tensor as PPO. Aircraft-specific axis
signs, gains and observation/command bindings are configuration data.
"""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from jsbsim_torch.math.rotation import to_euler
from jsbsim_torch.math.units import FT_TO_M

from jsblab.envs.mdp.flight_actions import NamedControlActionCfg
from jsblab.rl.policies import FlightPolicy, FlightPolicyCfg


@dataclass(frozen=True, kw_only=True)
class FeedbackObservationCfg:
    group: str = "actor"
    pitch: int = 1
    roll: int = 2
    body_velocity: tuple[int, int, int] = (3, 4, 5)
    body_rates: tuple[int, int, int] = (6, 7, 8)
    vertical_error: int = 9
    lateral_error_deg: int = 10
    speed_error_m_s: int | None = None
    velocity_to_m_s: float = FT_TO_M


@dataclass(frozen=True, kw_only=True)
class CascadedFlightPolicyCfg(FlightPolicyCfg):
    observations: FeedbackObservationCfg = FeedbackObservationCfg()
    vertical_mode: Literal["altitude", "pitch"] = "altitude"
    aileron: str = "fcs/aileron-cmd-norm"
    elevator: str = "fcs/elevator-cmd-norm"
    rudder: str = "fcs/rudder-cmd-norm"
    throttle: str | None = None
    surface_directions: tuple[float, float, float] = (1.0, -1.0, -1.0)
    bank_limit_rad: float = math.radians(25.0)
    pitch_limit_rad: float = math.radians(12.0)
    course_to_bank: float = 0.8
    altitude_to_pitch_rad_per_m: float = 0.008
    climb_to_pitch_rad_per_m_s: float = 0.045
    roll_kp: float = 0.9
    roll_kd: float = 0.35
    pitch_kp: float = 1.4
    pitch_kd: float = 0.45
    sideslip_kp: float = 0.5
    yaw_kd: float = 0.1
    speed_kp: float = 0.08

    def __post_init__(self):
        if self.vertical_mode not in ("altitude", "pitch"):
            raise ValueError("Unknown feedback vertical mode.")
        if (
            not 0 < self.bank_limit_rad < math.pi / 2
            or not 0 < self.pitch_limit_rad < math.pi / 2
        ):
            raise ValueError("Feedback attitude limits must be between zero and pi/2.")
        if len(self.surface_directions) != 3 or any(
            direction not in (-1.0, 1.0) for direction in self.surface_directions
        ):
            raise ValueError("Each surface direction must be +1 or -1.")
        if any(
            not math.isfinite(gain) or gain < 0
            for gain in (
                self.course_to_bank,
                self.altitude_to_pitch_rad_per_m,
                self.climb_to_pitch_rad_per_m_s,
                self.roll_kp,
                self.roll_kd,
                self.pitch_kp,
                self.pitch_kd,
                self.sideslip_kp,
                self.yaw_kd,
                self.speed_kp,
            )
        ):
            raise ValueError("Feedback gains must be finite and nonnegative.")

    def build(self, env) -> FlightPolicy:
        names = [self.aileron, self.elevator, self.rudder]
        if self.throttle is not None:
            names.append(self.throttle)
        actual_names = []
        for term in env.action_manager.active_terms:
            cfg = env.cfg.actions[term]
            if not isinstance(cfg, NamedControlActionCfg):
                raise TypeError(
                    "Feedback policy requires named flight-control actions."
                )
            if env.action_manager.get_term(term).action_dim != len(cfg.control_names):
                raise ValueError("Feedback policy requires scalar control channels.")
            if cfg.scale != 1.0 or cfg.offset != 0.0:
                raise ValueError("Feedback policy requires unit raw-action scaling.")
            if cfg.use_default_offset != (cfg.control_names == (self.throttle,)):
                raise ValueError(
                    "Feedback policy expects only throttle to be trim-relative."
                )
            actual_names.extend(cfg.control_names)
        if (
            len(set(names)) != len(names)
            or len(names) != len(actual_names)
            or set(names) != set(actual_names)
        ):
            raise ValueError(
                "Feedback policy control names must match the task action layout."
            )
        if (self.throttle is None) != (self.observations.speed_error_m_s is None):
            raise ValueError("Throttle and speed feedback must be configured together.")
        order = [names.index(name) for name in actual_names]
        trim_pitch = to_euler(env.sim.read_initial_state().quaternion)[:, 1]
        return CascadedFlightPolicy(self, trim_pitch, order)


class CascadedFlightPolicy:
    def __init__(self, cfg: CascadedFlightPolicyCfg, trim_pitch: torch.Tensor, order):
        self.cfg = cfg
        self.trim_pitch = trim_pitch
        self.order = order

    def __call__(self, observations) -> torch.Tensor:
        cfg, layout = self.cfg, self.cfg.observations
        obs = observations[layout.group]
        pitch, roll = obs[:, layout.pitch], obs[:, layout.roll]
        u, v, w = (obs[:, layout.body_velocity] * layout.velocity_to_m_s).unbind(-1)
        p, q, r = obs[:, layout.body_rates].unbind(-1)
        lateral_error = torch.deg2rad(obs[:, layout.lateral_error_deg])
        bank_target = (-cfg.course_to_bank * lateral_error).clamp(
            -cfg.bank_limit_rad, cfg.bank_limit_rad
        )
        vertical_error = obs[:, layout.vertical_error]
        if cfg.vertical_mode == "altitude":
            climb = u * pitch.sin() - (v * roll.sin() + w * roll.cos()) * pitch.cos()
            pitch_target = self.trim_pitch - (
                cfg.altitude_to_pitch_rad_per_m * vertical_error * FT_TO_M
                + cfg.climb_to_pitch_rad_per_m_s * climb
            )
        else:
            pitch_target = pitch - vertical_error
        pitch_target = pitch_target.clamp(-cfg.pitch_limit_rad, cfg.pitch_limit_rad)
        speed = torch.linalg.vector_norm(torch.stack((u, v, w), dim=-1), dim=-1)
        sideslip = torch.atan2(v, torch.sqrt(u.square() + w.square()))
        turn_rate = 9.80665 * bank_target.tan() / speed.clamp_min(1.0)
        roll_action = cfg.roll_kp * (bank_target - roll) - cfg.roll_kd * p
        pitch_action = cfg.pitch_kp * (pitch_target - pitch) - cfg.pitch_kd * q
        yaw_action = cfg.sideslip_kp * sideslip + cfg.yaw_kd * (turn_rate - r)
        controls = [
            (direction * action).clamp(-1.0, 1.0)
            for direction, action in zip(
                cfg.surface_directions,
                (roll_action, pitch_action, yaw_action),
                strict=True,
            )
        ]
        if layout.speed_error_m_s is not None:
            controls.append(
                (-cfg.speed_kp * obs[:, layout.speed_error_m_s]).clamp(-1, 1)
            )
        return torch.stack(controls, dim=-1)[:, self.order]
