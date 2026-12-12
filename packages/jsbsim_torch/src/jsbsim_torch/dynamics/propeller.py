"""Generic prescribed-RPM propeller using C_T(J)/C_P(J) tables (FDM-005).

Positive-powered, forward axial inflow only; no piston engine, windmilling,
reverse thrust, blade flapping, compressibility or aircraft-specific parameters.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ..math.tables import Table1D
from .state import Wrench


@dataclass
class PropellerResult:
    wrench: Wrench
    shaft_power: Tensor
    load_torque: Tensor
    induced_velocity: Tensor
    valid: Tensor


class Propeller:
    def __init__(self, diameter: Tensor, axis_body: Tensor, location_body: Tensor,
                 spin: Tensor, inertia: Tensor, thrust_coefficient: Table1D,
                 power_coefficient: Table1D):
        n = diameter.shape[0] if diameter.ndim == 1 else -1
        if n < 1 or axis_body.shape != (n, 3) or location_body.shape != (n, 3):
            raise ValueError("Propeller geometry requires diameter [N], axis/location [N,3]")
        if spin.shape != (n,) or inertia.shape != (n,):
            raise ValueError("Propeller spin/inertia require [N]")
        for x in (diameter, axis_body, location_body, spin, inertia, thrust_coefficient.rows, power_coefficient.rows):
            if x.device != diameter.device or x.dtype != diameter.dtype:
                raise ValueError("Propeller tensors/tables must share device/dtype")
            if not bool(torch.isfinite(x).all()):
                raise ValueError("Propeller parameters must be finite")
        if not bool(((diameter > 0) & (inertia > 0) & (spin.abs() == 1)).all()):
            raise ValueError("Diameter/inertia must be positive, spin must be +/-1")
        if not torch.allclose(torch.linalg.vector_norm(axis_body, dim=-1), torch.ones_like(diameter)):
            raise ValueError("Propeller axis must be unit length")
        if not bool((thrust_coefficient.values >= 0).all() & (power_coefficient.values >= 0).all()):
            raise ValueError("This propeller subset requires nonnegative CT and CP")
        self.diameter, self.axis, self.location, self.spin, self.inertia = (
            x.detach().clone() for x in (diameter, axis_body, location_body, spin, inertia))
        self.ct, self.cp = thrust_coefficient, power_coefficient

    def evaluate(self, omega: Tensor, air_velocity_body: Tensor, density: Tensor,
                 cg_body: Tensor, body_rate: Tensor) -> PropellerResult:
        """omega is nonnegative shaft speed rad/s; spin sets rotation sense.

        Rotor speed dynamics may use (drive_torque-load_torque)/inertia in an
        explicit system state. Body moments include reaction and gyroscopic
        torque at prescribed speed, but NOT motor spin-up reaction torque.
        """
        n_env = self.diameter.shape[0]
        for x, shape in ((omega, (n_env,)), (density, (n_env,)),
                         (air_velocity_body, (n_env, 3)), (cg_body, (n_env, 3)), (body_rate, (n_env, 3))):
            if x.shape != shape or x.device != self.diameter.device or x.dtype != self.diameter.dtype:
                raise ValueError("Propeller inputs must match batch, device and dtype")
        axial = (air_velocity_body*self.axis).sum(-1)
        turns = omega/(2*math.pi)
        j = axial / torch.where(turns > 0, turns*self.diameter, 1.)
        thrust = density*turns.square()*self.diameter**4*self.ct(j)
        torque = density*turns.square()*self.diameter**5*self.cp(j)/(2*math.pi)
        power = torque*omega
        momentum = self.axis*(self.spin*self.inertia*omega)[:, None]
        moment = -self.axis*(self.spin*torque)[:, None]-torch.linalg.cross(body_rate, momentum)
        force = self.axis*thrust[:, None]
        wrench = Wrench.at_point(force, self.location, cg_body, moment)
        area = math.pi*self.diameter.square()/4
        induced = -0.5*axial+torch.sqrt((0.5*axial).square()+thrust/(2*density*area))
        valid = (omega >= 0) & (density > 0) & (axial >= 0) & ((omega > 0) | (axial == 0))
        valid &= torch.isfinite(omega) & torch.isfinite(density) & torch.isfinite(air_velocity_body).all(-1)
        valid &= torch.isfinite(cg_body).all(-1) & torch.isfinite(body_rate).all(-1)
        # A table boundary is an explicit endpoint-clamp model, not an extrapolation.
        mask = valid[:, None]
        result_wrench = Wrench(torch.where(mask, wrench.force_body, torch.nan),
                               torch.where(mask, wrench.moment_body, torch.nan))
        return PropellerResult(result_wrench, torch.where(valid, power, torch.nan),
                               torch.where(valid, torque, torch.nan), torch.where(valid, induced, torch.nan), valid)
