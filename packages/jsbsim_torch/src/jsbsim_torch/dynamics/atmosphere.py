"""Dry standard atmosphere and aerodynamic velocity (FDM-003, NUM-002/008).

Standard lapse layers use geopotential height; input is geometric altitude MSL.
Valid geometric envelope: -500..80000 m. No moisture, gusts or temperature bias.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ..math.rotation import inverse_rotate
from ..math.units import FT_TO_M, LBF_TO_N
from ..profiling import physics_phase


@dataclass
class AtmosphereSample:
    temperature: Tensor
    pressure: Tensor
    density: Tensor
    speed_of_sound: Tensor
    valid: Tensor


class StandardAtmosphere:
    gas_constant = 287.05287
    gravity = 9.80665
    geopotential_radius = 6356766.0

    def __init__(self, *, device="cpu", dtype=torch.float32, profile="isa"):
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("Atmosphere requires float32/float64")
        self.profile = profile
        if profile == "isa":
            heights = [0.0, 11000.0, 20000.0, 32000.0, 47000.0, 51000.0, 71000.0]
            lapse = [-0.0065, 0.0, 0.001, 0.0028, 0.0, -0.0028, -0.002]
            temperatures, pressures = [288.15], [101325.0]
            source_temperatures = None
        elif profile == "jsbsim":
            # Fixed migration baseline v1.3.3, not a dependency version selector.
            # Retain its rounded imperial knots and constants, then convert to SI.
            knots_ft = [
                0.0,
                36089.2388,
                65616.7979,
                104986.8766,
                154199.4751,
                167322.8346,
                232939.6325,
                278385.8268,
            ]
            knots_rankine = [
                518.67,
                389.97,
                389.97,
                411.57,
                487.17,
                487.17,
                386.37,
                336.5028,
            ]
            node_h = [h * FT_TO_M for h in knots_ft]
            source_temperatures = [t / 1.8 for t in knots_rankine]
            heights = node_h[:-1]
            lapse = [
                (source_temperatures[i + 1] - source_temperatures[i])
                / (node_h[i + 1] - node_h[i])
                for i in range(len(heights))
            ]
            self.gas_constant = 8.31432 / 0.0289645
            # Convert physical psf to Pa, not JSBSim's rounded display psftopa=47.88.
            pressures = [2116.228 * LBF_TO_N / FT_TO_M**2]
            temperatures = [source_temperatures[0]]
        else:
            raise ValueError("Atmosphere profile must be 'isa' or 'jsbsim'")
        for i in range(len(heights) - 1):
            dh = heights[i + 1] - heights[i]
            t, p, l = temperatures[-1], pressures[-1], lapse[i]
            next_t = (
                t + l * dh
                if source_temperatures is None
                else source_temperatures[i + 1]
            )
            next_p = (
                p * (t / next_t) ** (self.gravity / (self.gas_constant * l))
                if l
                else p * math.exp(-self.gravity * dh / (self.gas_constant * t))
            )
            temperatures.append(next_t)
            pressures.append(next_p)
        self.heights, self.lapse, self.temperatures, self.pressures = (
            torch.tensor(x, device=device, dtype=dtype)
            for x in (heights, lapse, temperatures, pressures)
        )

    @physics_phase("Atmosphere", kernel=True)
    def __call__(self, altitude_m: Tensor) -> AtmosphereSample:
        if (
            altitude_m.device != self.heights.device
            or altitude_m.dtype != self.heights.dtype
        ):
            raise ValueError("Altitude must share atmosphere device and dtype")
        valid = (
            torch.isfinite(altitude_m) & (altitude_m >= -500) & (altitude_m <= 80000)
        )
        safe = torch.where(valid, altitude_m, 0.0)
        h = self.geopotential_radius * safe / (self.geopotential_radius + safe)
        layer = (
            torch.searchsorted(self.heights, h.contiguous(), right=True) - 1
        ).clamp(0, 6)
        dh, lapse = h - self.heights[layer], self.lapse[layer]
        base_t, base_p = self.temperatures[layer], self.pressures[layer]
        temperature = base_t + lapse * dh
        safe_lapse = torch.where(lapse != 0, lapse, 1.0)
        power_pressure = base_p * (base_t / temperature).pow(
            self.gravity / (self.gas_constant * safe_lapse)
        )
        exp_pressure = base_p * torch.exp(
            -self.gravity * dh / (self.gas_constant * base_t)
        )
        pressure = torch.where(lapse != 0, power_pressure, exp_pressure)
        density = pressure / (self.gas_constant * temperature)
        sound = torch.sqrt(1.4 * self.gas_constant * temperature)
        values = [
            torch.where(valid, x, torch.nan)
            for x in (temperature, pressure, density, sound)
        ]
        return AtmosphereSample(*values, valid)


@dataclass
class AirData:
    velocity_body: Tensor
    speed: Tensor
    alpha: Tensor
    beta: Tensor
    dynamic_pressure: Tensor
    low_speed: Tensor


def air_data(
    velocity_body: Tensor,
    quaternion: Tensor,
    wind_ned: Tensor,
    density: Tensor,
    *,
    minimum_speed: float = 1e-6,
) -> AirData:
    """Ground velocity minus wind velocity; alpha/beta=0 at low speed, flagged."""
    relative = velocity_body - inverse_rotate(quaternion, wind_ned)
    return air_data_from_relative(relative, density, minimum_speed=minimum_speed)


def speed_and_alpha(relative: Tensor, *, minimum_speed: float = 1e-6):
    """Compute speed, angle of attack and low-speed flag without atmosphere data."""
    if not math.isfinite(minimum_speed) or minimum_speed <= 0:
        raise ValueError("minimum_speed must be positive and finite")
    u, _, w = relative.unbind(-1)
    speed = torch.linalg.vector_norm(relative, dim=-1)
    low = speed < minimum_speed
    alpha = torch.where(low, 0.0, torch.atan2(w, u))
    return speed, alpha, low


def air_data_from_relative(
    relative: Tensor, density: Tensor, *, minimum_speed: float = 1e-6
) -> AirData:
    """Compute aerodynamic quantities from air-relative velocity in body axes."""
    speed, alpha, low = speed_and_alpha(relative, minimum_speed=minimum_speed)
    u, v, w = relative.unbind(-1)
    beta = torch.where(low, 0.0, torch.atan2(v, torch.sqrt(u * u + w * w)))
    return AirData(relative, speed, alpha, beta, 0.5 * density * speed.square(), low)
