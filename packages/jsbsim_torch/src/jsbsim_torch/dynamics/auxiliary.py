"""Shared local-flow and dimensionless flight quantities (BKE-022)."""

import math
from dataclasses import dataclass

import torch

from ..math._checks import parameter, tensor
from ..math.rotation import inverse_rotate, rotate
from .atmosphere import StandardAtmosphere, air_data


def point_air_velocity(state, points_body, cg_body, wind_ned):
    """[N,K,3] local air velocity: V_CG + omega x arm - local wind.

    Locations are body FRD/metres about the same datum. wind_ned is the wind at
    EACH point, not necessarily the CG wind; no spatial-gradient inference.
    """
    n = state.data.shape[0]
    if points_body.ndim != 3 or points_body.shape[0] != n or points_body.shape[2] != 3:
        raise ValueError("Points require [N,K,3]")
    tensor(points_body, points_body.shape, state.data)
    tensor(cg_body, (n, 3), state.data)
    tensor(wind_ned, points_body.shape, state.data)
    arm = points_body - cg_body[:, None, :]
    velocity = state.velocity_body[:, None, :] + torch.linalg.cross(
        state.omega_body[:, None, :].expand_as(arm), arm
    )
    return velocity - inverse_rotate(state.quaternion[:, None, :], wind_ned)


def normalized_rates(omega_body, airspeed, reference_lengths, *, minimum_speed=1e-6):
    """Return [p*b,q*c,r*b]/(2V) and a low-speed flag; flagged rates are zero."""
    if not math.isfinite(minimum_speed) or minimum_speed <= 0:
        raise ValueError("minimum_speed must be positive and finite")
    if omega_body.ndim != 2 or omega_body.shape[1] != 3:
        raise ValueError("Body rates require [N,3]")
    tensor(airspeed, (omega_body.shape[0],), omega_body)
    tensor(reference_lengths, omega_body.shape, omega_body)
    low = airspeed < minimum_speed
    valid = (airspeed >= 0) & torch.isfinite(airspeed) & (reference_lengths > 0).all(-1)
    valid &= torch.isfinite(omega_body).all(-1) & torch.isfinite(reference_lengths).all(
        -1
    )
    rates = (
        omega_body * reference_lengths / (2 * torch.where(low, 1.0, airspeed)[:, None])
    )
    rates = torch.where(low[:, None], 0.0, rates)
    return torch.where(valid[:, None], rates, torch.nan), low


@dataclass
class FlightSample:
    atmosphere: object
    air: object
    wind_ned: torch.Tensor
    mach: torch.Tensor
    ground_velocity_ned: torch.Tensor
    height_agl: torch.Tensor
    cg_position_velocity_ned: torch.Tensor | None = None


class FlightEnvironment:
    """Pure stage-local atmosphere/wind sampling in a fixed local NED frame."""

    def __init__(
        self, origin_altitude, terrain_altitude, wind, *, gusts=(), profile="isa"
    ):
        self.origin = parameter(origin_altitude)
        if self.origin.ndim != 1 or self.origin.numel() < 1:
            raise ValueError("Origin altitude requires [N] metres MSL")
        self.terrain = parameter(
            terrain_altitude, shape=self.origin.shape, reference=self.origin
        )
        gusts = tuple(gusts)
        if not callable(wind) or not all(callable(g) for g in gusts):
            raise TypeError("Wind and gusts must be pure callables")
        self.wind, self.gusts = wind, gusts
        self.atmosphere = StandardAtmosphere(
            device=self.origin.device, dtype=self.origin.dtype, profile=profile
        )

    def wind_at(self, position_ned, time):
        tensor(position_ned, (self.origin.numel(), 3), self.origin)
        tensor(time, self.origin.shape, self.origin)
        altitude = self.origin - position_ned[:, 2]
        wind = self.wind(altitude - self.terrain, time)
        tensor(wind, position_ned.shape, self.origin)
        for gust in self.gusts:
            value = gust(time)
            tensor(value, wind.shape, self.origin)
            wind = wind + value
        return wind

    def sample(self, state, time, *, additional_wind=None, cg_dot_body=None):
        tensor(state.data, (self.origin.numel(), state.data.shape[1]), self.origin)
        wind = self.wind_at(state.position_ned, time)
        if additional_wind is not None:
            tensor(additional_wind, wind.shape, self.origin)
            wind = wind + additional_wind
        altitude = self.origin - state.position_ned[:, 2]
        atmosphere = self.atmosphere(altitude)
        air = air_data(state.velocity_body, state.quaternion, wind, atmosphere.density)
        if cg_dot_body is None:
            cg_dot_body = torch.zeros_like(state.position_ned)
        tensor(cg_dot_body, state.position_ned.shape, state.data)
        return FlightSample(
            atmosphere,
            air,
            wind,
            air.speed / atmosphere.speed_of_sound,
            rotate(state.quaternion, state.velocity_body),
            altitude - self.terrain,
            rotate(state.quaternion, state.velocity_body + cg_dot_body),
        )
