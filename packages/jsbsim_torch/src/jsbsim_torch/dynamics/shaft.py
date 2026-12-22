"""Fixed-axis, axisymmetric rotor dynamics using absolute axial speed (BKE-023).

Carrier inertia includes rotor transverse inertia but excludes rotor axial
inertia. This convention closes body/shaft angular momentum without solving an
implicit body-acceleration loop. No gearbox, reverse inflow or blade dynamics.
"""

from dataclasses import dataclass

import torch

from ..math._checks import parameter, tensor
from ..profiling import physics_phase
from .mass import MassProperties
from .propeller import Propeller
from .state import Wrench


class TorqueSpeedDrive:
    """Calibrated positive torque envelope, not a JSBSim electric-engine port.

    Torque = stall * clamp(command,0,1) * clamp(1-speed/no_load,0,1).
    Does not infer electrical power, battery, regeneration or efficiency.
    """

    def __init__(self, stall_torque, no_load_speed):
        self.stall = parameter(stall_torque)
        if self.stall.ndim != 1 or self.stall.numel() < 1:
            raise ValueError("Drive parameters require [N]")
        self.no_load = parameter(
            no_load_speed, shape=self.stall.shape, reference=self.stall
        )
        if not bool(((self.stall >= 0) & (self.no_load > 0)).all()):
            raise ValueError(
                "Stall torque must be nonnegative and no-load speed positive"
            )

    def __call__(self, command, relative_speed):
        tensor(command, self.stall.shape, self.stall)
        tensor(relative_speed, self.stall.shape, self.stall)
        torque = (
            self.stall
            * command.clamp(0, 1)
            * (1 - relative_speed / self.no_load).clamp(0, 1)
        )
        valid = (
            torch.isfinite(command)
            & torch.isfinite(relative_speed)
            & (relative_speed >= 0)
        )
        return torch.where(valid, torque, torch.nan)


def carrier_mass_properties(locked_properties, rotors):
    """Subtract sum(J_axis*a*a^T) from locked body+rotor inertia, cold path.

    `rotors` are Propeller objects (or DynamicPropeller objects). Mass and CG
    are unchanged. Existing validation rejects singular/nonphysical results.
    Do not apply this conversion twice or to already-carrier inertia.
    """
    inertia = locked_properties.inertia.clone()
    for rotor in rotors:
        propeller = rotor.propeller if isinstance(rotor, DynamicPropeller) else rotor
        if not isinstance(propeller, Propeller):
            raise TypeError("Carrier conversion requires propellers")
        tensor(propeller.inertia, locked_properties.mass.shape, locked_properties.mass)
        inertia -= (
            propeller.inertia[:, None, None]
            * propeller.axis[:, :, None]
            * propeller.axis[:, None, :]
        )
    return MassProperties(locked_properties.mass, locked_properties.cg_body, inertia)


@dataclass
class DynamicPropellerResult:
    wrench: Wrench
    absolute_speed_dot: torch.Tensor
    relative_speed: torch.Tensor
    drive_power: torch.Tensor
    aerodynamic_power: torch.Tensor
    load_torque: torch.Tensor
    valid: torch.Tensor
    induced_velocity: torch.Tensor


class DynamicPropeller:
    """Reuse Propeller load tables with explicit signed absolute axial speed.

    nu = axis dot omega_body + spin*relative_speed; nu_dot = spin*(drive-Q)/J.
    Body moment is -spin*drive*axis - omega_body x (J*nu*axis), plus the thrust
    lever arm. Props must use CARRIER inertia. A fixed-speed Propeller wrench
    must not also be added for the same rotor (double reaction/gyroscopic load).
    """

    def __init__(self, propeller: Propeller):
        if not isinstance(propeller, Propeller):
            raise TypeError("DynamicPropeller requires a Propeller")
        self.propeller = propeller

    def absolute_speed(self, relative_speed, body_rate):
        p = self.propeller
        tensor(relative_speed, p.diameter.shape, p.diameter)
        tensor(body_rate, p.axis.shape, p.axis)
        return (body_rate * p.axis).sum(-1) + p.spin * relative_speed

    def relative_speed(self, absolute_speed, body_rate):
        p = self.propeller
        tensor(absolute_speed, p.diameter.shape, p.diameter)
        tensor(body_rate, p.axis.shape, p.axis)
        return p.spin * (absolute_speed - (body_rate * p.axis).sum(-1))

    @physics_phase("Shaft dynamics", kernel=True)
    def evaluate(
        self,
        absolute_speed,
        drive_torque,
        air_velocity_body,
        density,
        cg_body,
        body_rate,
        *,
        speed_of_sound: torch.Tensor | None = None,
    ) -> DynamicPropellerResult:
        p = self.propeller
        tensor(drive_torque, p.diameter.shape, p.diameter)
        relative = self.relative_speed(absolute_speed, body_rate)
        # Suppress the fixed-RPM gyro term; replace its axial reaction below.
        loads = p.evaluate(
            relative,
            air_velocity_body,
            density,
            cg_body,
            torch.zeros_like(body_rate),
            speed_of_sound=speed_of_sound,
        )
        speed_dot = p.spin * (drive_torque - loads.load_torque) / p.inertia
        momentum = p.axis * (p.inertia * absolute_speed)[:, None]
        correction = p.axis * (p.spin * (loads.load_torque - drive_torque))[:, None]
        moment = (
            loads.wrench.moment_body
            + correction
            - torch.linalg.cross(body_rate, momentum)
        )
        valid = (
            loads.valid
            & torch.isfinite(absolute_speed)
            & torch.isfinite(drive_torque)
            & torch.isfinite(body_rate).all(-1)
        )
        wrench = Wrench(
            torch.where(valid[:, None], loads.wrench.force_body, torch.nan),
            torch.where(valid[:, None], moment, torch.nan),
        )
        return DynamicPropellerResult(
            wrench,
            torch.where(valid, speed_dot, torch.nan),
            relative,
            drive_torque * relative,
            loads.shaft_power,
            loads.load_torque,
            valid,
            loads.induced_velocity,
        )
