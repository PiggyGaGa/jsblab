"""Batched naturally aspirated piston power and fuel demand in SI."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ..math._checks import tensor
from ..math.tables import Table1D
from ..math.units import HP_TO_W

# JSBSim v1.3.3 FGPiston default mixture-efficiency correlation.
_MIXTURE_EFFICIENCY = (
    (0.05000, 0.00000),
    (0.05137, 0.00862),
    (0.05179, 0.21552),
    (0.05430, 0.48276),
    (0.05842, 0.70690),
    (0.06312, 0.83621),
    (0.06942, 0.93103),
    (0.07786, 1.00000),
    (0.08845, 1.00000),
    (0.09270, 0.98276),
    (0.10120, 0.93103),
    (0.11455, 0.72414),
    (0.12158, 0.45690),
    (0.12435, 0.23276),
    (0.12500, 0.00000),
)


@dataclass(frozen=True)
class PistonParameters:
    displacement_m3: float
    indicated_sfc_kg_j: float
    idle_speed_rad_s: float
    rated_speed_rad_s: float
    min_manifold_pa: float
    max_manifold_pa: float
    stroke_m: float
    peak_piston_speed_m_s: float
    strokes_per_cycle: float = 4.0
    volumetric_efficiency: float = 0.85
    compression_ratio: float = 8.5
    static_friction_w: float = 1.5 * HP_TO_W
    static_fmep_pa: float = 46_500.0
    dynamic_fmep_pa_per_m_s: float = 18_400.0
    ram_air_factor: float = 1.0
    airbox_impedance: float | None = None


@dataclass
class PistonDemand:
    manifold_pressure: Tensor
    air_rate: Tensor
    fuel_rate: Tensor
    loss_power: Tensor
    shaft_speed: Tensor
    valid: Tensor


@dataclass
class PistonResult:
    shaft_power: Tensor
    shaft_torque: Tensor
    fuel_demand: Tensor
    fuel_delivery: Tensor
    manifold_pressure: Tensor
    valid: Tensor


class PistonEngine:
    """Quasi-steady manifold and mixture for a running, direct-drive piston engine."""

    def __init__(
        self, parameters: PistonParameters, *, device="cpu", dtype=torch.float32
    ):
        p = parameters
        if not (
            all(math.isfinite(value) for value in vars(p).values() if value is not None)
            and p.displacement_m3 > 0
            and p.indicated_sfc_kg_j > 0
            and 0 < p.idle_speed_rad_s < p.rated_speed_rad_s
            and 0 < p.min_manifold_pa < p.max_manifold_pa < 101_320.73
            and p.stroke_m > 0
            and p.peak_piston_speed_m_s > 0
            and p.strokes_per_cycle in (2.0, 4.0)
            and 0 < p.volumetric_efficiency <= 1
            and p.compression_ratio > 1
            and min(p.static_friction_w, p.static_fmep_pa, p.dynamic_fmep_pa_per_m_s)
            >= 0
            and 0 <= p.ram_air_factor <= 1
        ):
            raise ValueError(
                "Piston parameters are outside the naturally aspirated envelope."
            )
        self.parameters = p
        self._piston_speed_per_rad = p.stroke_m / math.pi
        rated_z = p.peak_piston_speed_m_s / (
            self._piston_speed_per_rad * p.rated_speed_rad_s
        )
        idle_z = p.peak_piston_speed_m_s / (
            self._piston_speed_per_rad * p.idle_speed_rad_s
        )
        airbox = p.airbox_impedance
        if airbox is None:
            airbox = rated_z * (101_320.73 / p.max_manifold_pa - 1)
        throttle = idle_z * (101_320.73 / p.min_manifold_pa - 1) - airbox
        if min(airbox, throttle) < 0 or not math.isfinite(airbox + throttle):
            raise ValueError("Piston intake impedances must be finite and nonnegative.")
        self._airbox, self._throttle = airbox, throttle
        rows, values = torch.tensor(
            _MIXTURE_EFFICIENCY, device=device, dtype=dtype
        ).unbind(-1)
        self._mixture_efficiency = Table1D(rows, values)

    def demand(
        self,
        shaft_speed: Tensor,
        throttle: Tensor,
        mixture: Tensor,
        pressure: Tensor,
        temperature: Tensor,
        mach: Tensor,
    ) -> PistonDemand:
        """Sample requested fuel in kg/s at the current running condition."""
        reference = self._mixture_efficiency.rows
        if shaft_speed.ndim != 1 or shaft_speed.numel() == 0:
            raise ValueError("Piston inputs require a nonempty [N] batch.")
        for value in (shaft_speed, throttle, mixture, pressure, temperature, mach):
            tensor(value, shaft_speed.shape, reference)
        valid = (
            torch.isfinite(shaft_speed)
            & (shaft_speed >= 0)
            & torch.isfinite(throttle)
            & torch.isfinite(mixture)
            & torch.isfinite(pressure)
            & (pressure > 0)
            & torch.isfinite(temperature)
            & (temperature > 0)
            & (mach >= 0)
            & (mach < 1)
        )
        p = self.parameters
        piston_speed = shaft_speed * self._piston_speed_per_rad
        restriction = (
            self._airbox + self._throttle * (1 - throttle.clamp(0, 1)).square()
        )
        ram_pressure = pressure * (
            1 + p.ram_air_factor * ((1 + 0.2 * mach.square()) ** 3.5 - 1)
        )
        manifold = ram_pressure / (
            1 + restriction * piston_speed / p.peak_piston_speed_m_s
        )

        gamma = 1.3
        ratio = (pressure / manifold.clamp_min(1)).clamp_max(p.compression_ratio)
        ve = (
            (gamma - 1) + (p.compression_ratio - ratio) / (p.compression_ratio - 1)
        ) / gamma
        cycle_volume_rate = (
            p.displacement_m3 * shaft_speed / (math.pi * p.strokes_per_cycle)
        )
        air_rate = (
            cycle_volume_rate
            * p.volumetric_efficiency
            * ve
            * manifold
            / (287.3 * temperature)
        )
        fuel_rate = air_rate * (1.3 * 101_325.0 / 14.7) * mixture.clamp(0, 1) / pressure

        pumping = (manifold - pressure) * p.volumetric_efficiency
        friction = p.static_fmep_pa + p.dynamic_fmep_pa_per_m_s * piston_speed
        static = p.static_friction_w * (shaft_speed / p.idle_speed_rad_s).clamp(0, 1)
        loss_power = (friction - pumping) * cycle_volume_rate + static
        valid &= (
            torch.isfinite(fuel_rate) & (fuel_rate >= 0) & torch.isfinite(loss_power)
        )
        return PistonDemand(
            manifold,
            air_rate,
            torch.where(valid, fuel_rate, torch.nan),
            loss_power,
            shaft_speed,
            valid,
        )

    def evaluate(
        self, demand: PistonDemand, *, fuel_delivery: Tensor | None = None
    ) -> PistonResult:
        """Apply delivered fuel, including lean power loss and unfueled drag."""
        rate = demand.fuel_rate if fuel_delivery is None else fuel_delivery
        tensor(rate, demand.fuel_rate.shape, demand.fuel_rate)
        valid = demand.valid & torch.isfinite(rate) & (rate >= 0)
        air = demand.air_rate
        fuel_air_ratio = rate / torch.where(air > 0, air, 1.0)
        efficiency = self._mixture_efficiency(fuel_air_ratio)
        indicated = torch.where(
            air > 0, rate * efficiency / self.parameters.indicated_sfc_kg_j, 0.0
        )
        speed = demand.shaft_speed
        # Below idle, bound torque and taper it to zero so a warm-running
        # model can coast toward zero without a singular constant-power load.
        torque = (indicated - demand.loss_power) / speed.clamp_min(
            self.parameters.idle_speed_rad_s
        )
        power = torque * speed
        valid &= torch.isfinite(torque) & torch.isfinite(power)
        return PistonResult(
            torch.where(valid, power, torch.nan),
            torch.where(valid, torque, torch.nan),
            demand.fuel_rate,
            torch.where(valid, rate, torch.nan),
            torch.where(valid, demand.manifold_pressure, torch.nan),
            valid,
        )
