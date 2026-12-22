"""Shared local-flow and dimensionless flight quantities (BKE-022)."""

import math
from dataclasses import dataclass

import torch

from ..math._checks import parameter, tensor
from ..math.rotation import apply_matrix
from ..profiling import physics_phase
from .atmosphere import StandardAtmosphere, air_data_from_relative, speed_and_alpha


def point_air_velocity(state, points_body, cg_body, wind_ned, *, body_to_ned=None):
    """[N,K,3] local air velocity: V_CG + omega x arm - local wind.

    Locations are body FRD/metres about the same datum. wind_ned is the wind at
    EACH point. A supplied body_to_ned must belong to this exact stage.
    """
    n = state.data.shape[0]
    if points_body.ndim != 3 or points_body.shape[0] != n or points_body.shape[2] != 3:
        raise ValueError("Points require [N,K,3]")
    tensor(points_body, points_body.shape, state.data)
    tensor(cg_body, (n, 3), state.data)
    tensor(wind_ned, points_body.shape, state.data)
    if body_to_ned is None:
        body_to_ned = state.body_to_ned
    else:
        tensor(body_to_ned, (n, 3, 3), state.data)
    return point_flow(
        state.velocity_body,
        state.omega_body,
        points_body,
        cg_body,
        wind_ned,
        body_to_ned,
    )


@physics_phase("Point flow", kernel=True)
def point_flow(velocity_body, omega_body, points_body, cg_body, wind_ned, body_to_ned):
    """Tensor kernel for validated point-flow inputs."""
    arm = points_body - cg_body[:, None, :]
    velocity = velocity_body[:, None, :] + torch.linalg.cross(
        omega_body[:, None, :].expand_as(arm), arm
    )
    return velocity - apply_matrix(body_to_ned[:, None].transpose(-1, -2), wind_ned)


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
    body_to_ned: torch.Tensor | None = None

    def rotation_for(self, state) -> torch.Tensor:
        """Allow caller-built samples without a precomputed stage rotation."""
        return state.body_to_ned if self.body_to_ned is None else self.body_to_ned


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

    def wind_at_points(self, positions_ned, time):
        """Sample [N,K,3] locations; retain the scalar-point callback contract."""
        n = self.origin.numel()
        if (
            positions_ned.ndim != 3
            or positions_ned.shape[0] != n
            or positions_ned.shape[1] < 1
            or positions_ned.shape[2] != 3
        ):
            raise ValueError("Wind positions require [N,K,3], K >= 1.")
        tensor(positions_ned, positions_ned.shape, self.origin)
        tensor(time, self.origin.shape, self.origin)
        sample_points = getattr(self.wind, "sample_points", None)
        if not callable(sample_points):
            return torch.stack(
                [self.wind_at(point, time) for point in positions_ned.unbind(1)], 1
            )
        altitude = self.origin[:, None] - positions_ned[..., 2]
        wind = sample_points(altitude - self.terrain[:, None], time)
        tensor(wind, positions_ned.shape, self.origin)
        for gust in self.gusts:
            value = gust(time)
            tensor(value, (n, 3), self.origin)
            wind = wind + value[:, None]
        return wind

    def _flow_inputs(self, state, time, additional_wind):
        tensor(state.data, (self.origin.numel(), state.data.shape[1]), self.origin)
        wind = self.wind_at(state.position_ned, time)
        if additional_wind is not None:
            tensor(additional_wind, wind.shape, self.origin)
            wind = wind + additional_wind
        # All vectors in this sample share the same normalized attitude. Never
        # retain a matrix on the environment across state changes or RK stages.
        body_to_ned = state.body_to_ned
        return wind, body_to_ned

    @physics_phase("Air data and environment")
    def angle_of_attack(self, state, time, *, additional_wind=None):
        """Read alpha for sampled histories without constructing a full flight sample."""
        wind, body_to_ned = self._flow_inputs(state, time, additional_wind)
        return _flow_alpha(state.velocity_body, body_to_ned, wind)

    @physics_phase("Air data kernel", kernel=True)
    def _sample(self, position_down, velocity, body_to_ned, wind, cg_dot_body):
        altitude = self.origin - position_down
        relative = velocity - apply_matrix(body_to_ned.transpose(-1, -2), wind)
        atmosphere = self.atmosphere(altitude)
        air = air_data_from_relative(relative, atmosphere.density)
        ground_velocity = apply_matrix(body_to_ned, velocity)
        if cg_dot_body is None:
            cg_velocity = ground_velocity.clone()
        else:
            cg_velocity = apply_matrix(body_to_ned, velocity + cg_dot_body)
        return FlightSample(
            atmosphere,
            air,
            wind,
            air.speed / atmosphere.speed_of_sound,
            ground_velocity,
            altitude - self.terrain,
            cg_velocity,
            body_to_ned,
        )

    @physics_phase("Air data and environment")
    def sample(self, state, time, *, additional_wind=None, cg_dot_body=None):
        wind, body_to_ned = self._flow_inputs(state, time, additional_wind)
        if cg_dot_body is not None:
            tensor(cg_dot_body, state.position_ned.shape, state.data)
        return self._sample(
            state.position_ned[:, 2],
            state.velocity_body,
            body_to_ned,
            wind,
            cg_dot_body,
        )


@physics_phase("Angle of attack", kernel=True)
def _flow_alpha(velocity, body_to_ned, wind):
    relative = velocity - apply_matrix(body_to_ned.transpose(-1, -2), wind)
    return speed_and_alpha(relative)[1]
