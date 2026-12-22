"""Fixed-pitch propeller loads from advance ratio and optional tip Mach tables."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ..math._checks import finite_rows
from ..math.tables import PackedTables, Table1D
from ..profiling import physics_phase
from .state import Wrench


@dataclass
class PropellerResult:
    wrench: Wrench
    shaft_power: Tensor
    load_torque: Tensor
    induced_velocity: Tensor
    valid: Tensor


class Propeller:
    def __init__(
        self,
        diameter: Tensor,
        axis_body: Tensor,
        location_body: Tensor,
        spin: Tensor,
        inertia: Tensor,
        thrust_coefficient: Table1D,
        power_coefficient: Table1D,
        *,
        thrust_mach: Table1D | None = None,
        power_mach: Table1D | None = None,
        allow_signed_thrust: bool = False,
        p_factor: Tensor | None = None,
        disk_frame_body: Tensor | None = None,
    ):
        n = diameter.shape[0] if diameter.ndim == 1 else -1
        if n < 1 or axis_body.shape != (n, 3) or location_body.shape != (n, 3):
            raise ValueError(
                "Propeller geometry requires diameter [N], axis/location [N,3]"
            )
        if spin.shape != (n,) or inertia.shape != (n,):
            raise ValueError("Propeller spin/inertia require [N]")
        for x in (
            diameter,
            axis_body,
            location_body,
            spin,
            inertia,
            thrust_coefficient.rows,
            power_coefficient.rows,
        ):
            if x.device != diameter.device or x.dtype != diameter.dtype:
                raise ValueError("Propeller tensors/tables must share device/dtype")
            if not bool(torch.isfinite(x).all()):
                raise ValueError("Propeller parameters must be finite")
        if not bool(((diameter > 0) & (inertia > 0) & (spin.abs() == 1)).all()):
            raise ValueError("Diameter/inertia must be positive, spin must be +/-1")
        if not torch.allclose(
            torch.linalg.vector_norm(axis_body, dim=-1), torch.ones_like(diameter)
        ):
            raise ValueError("Propeller axis must be unit length")
        if not bool((power_coefficient.values >= 0).all()):
            raise ValueError("Power coefficients must be nonnegative")
        if not allow_signed_thrust and not bool((thrust_coefficient.values >= 0).all()):
            raise ValueError("Signed thrust coefficients require allow_signed_thrust")
        for curve in (thrust_mach, power_mach):
            if curve is not None and (
                curve.rows.device != diameter.device
                or curve.rows.dtype != diameter.dtype
                or not bool((curve.values >= 0).all())
            ):
                raise ValueError(
                    "Mach curves require nonnegative factors and propeller device/dtype"
                )
        if (p_factor is None) != (disk_frame_body is None):
            raise ValueError(
                "P-factor requires both its length scale and the disk frame"
            )
        if p_factor is not None and disk_frame_body is not None:
            if (
                p_factor.shape != (n,)
                or disk_frame_body.shape != (n, 3, 3)
                or any(
                    x.device != diameter.device or x.dtype != diameter.dtype
                    for x in (p_factor, disk_frame_body)
                )
                or not bool((torch.isfinite(p_factor) & (p_factor >= 0)).all())
            ):
                raise ValueError(
                    "P-factor requires finite nonnegative [N] and a matching [N,3,3] frame"
                )
            identity = torch.eye(
                3, device=diameter.device, dtype=diameter.dtype
            ).expand(n, -1, -1)
            tolerance = 32 * torch.finfo(diameter.dtype).eps
            if (
                not torch.allclose(
                    disk_frame_body.transpose(-1, -2) @ disk_frame_body,
                    identity,
                    atol=tolerance,
                )
                or not torch.allclose(
                    disk_frame_body[..., 0], axis_body, atol=tolerance
                )
                or not bool((torch.linalg.det(disk_frame_body) > 0).all())
            ):
                raise ValueError(
                    "Disk frame must be right-handed and aligned with the propeller axis"
                )
        self.diameter, self.axis, self.location, self.spin, self.inertia = (
            x.detach().clone()
            for x in (diameter, axis_body, location_body, spin, inertia)
        )
        self.ct, self.cp = thrust_coefficient, power_coefficient
        self.thrust_mach, self.power_mach = thrust_mach, power_mach
        # Group the fixed advance-ratio and optional Mach curves. Each has
        # its own knots, and the two Mach corrections are independently optional.
        mach_curves = tuple(t for t in (thrust_mach, power_mach) if t is not None)
        self._curves = (
            PackedTables((self.ct, self.cp, *mach_curves)) if mach_curves else None
        )
        self.allow_signed_thrust = allow_signed_thrust
        self.p_factor = None if p_factor is None else p_factor.detach().clone()
        self.disk_frame = (
            None if disk_frame_body is None else disk_frame_body.detach().clone()
        )

    @physics_phase("Propeller", kernel=True)
    def evaluate(
        self,
        omega: Tensor,
        air_velocity_body: Tensor,
        density: Tensor,
        cg_body: Tensor,
        body_rate: Tensor,
        *,
        speed_of_sound: Tensor | None = None,
    ) -> PropellerResult:
        """Evaluate shaft speed in rad/s and hub-relative airspeed in body axes.

        The wrench includes the steady reaction and gyroscopic moment.
        DynamicPropeller replaces those terms when speed is a dynamic state.
        Mach tables require the atmospheric speed of sound in m/s.
        """
        n_env = self.diameter.shape[0]
        for x, shape in (
            (omega, (n_env,)),
            (density, (n_env,)),
            (air_velocity_body, (n_env, 3)),
            (cg_body, (n_env, 3)),
            (body_rate, (n_env, 3)),
        ):
            if (
                x.shape != shape
                or x.device != self.diameter.device
                or x.dtype != self.diameter.dtype
            ):
                raise ValueError("Propeller inputs must match batch, device and dtype")
        axial = (air_velocity_body * self.axis).sum(-1)
        turns = omega / (2 * math.pi)
        j = axial / torch.where(turns > 0, turns * self.diameter, 1.0)
        valid = (
            (omega >= 0) & (density > 0) & (axial >= 0) & ((omega > 0) | (axial == 0))
        )
        if self._curves is None:
            ct, cp = self.ct(j), self.cp(j)
        else:
            if (
                speed_of_sound is None
                or speed_of_sound.shape != omega.shape
                or speed_of_sound.device != omega.device
                or speed_of_sound.dtype != omega.dtype
            ):
                raise ValueError(
                    "Mach curves require speed_of_sound [N] on the propeller device/dtype"
                )
            valid &= (speed_of_sound > 0) & torch.isfinite(speed_of_sound)
            tip_mach = torch.hypot(0.5 * self.diameter * omega, axial) / speed_of_sound
            queries = [j, j]
            if self.thrust_mach is not None:
                queries.append(tip_mach)
            if self.power_mach is not None:
                queries.append(tip_mach)
            ct, cp, *factors = self._curves(torch.stack(queries)).unbind(0)
            if self.thrust_mach is not None:
                ct = ct * factors[0]
            if self.power_mach is not None:
                cp = cp * factors[-1]
        load_scale = density * turns.square()
        thrust = load_scale * self.diameter**4 * ct
        torque = load_scale * self.diameter**5 * cp / (2 * math.pi)
        power = torque * omega
        momentum = self.axis * (self.spin * self.inertia * omega)[:, None]
        moment = -self.axis * (self.spin * torque)[:, None] - torch.linalg.cross(
            body_rate, momentum
        )
        force = self.axis * thrust[:, None]
        area = math.pi * self.diameter.square() / 4
        disk_term = (0.5 * axial).square() + thrust / (2 * density * area)
        induced = -0.5 * axial
        if self.allow_signed_thrust:
            induced = induced + disk_term.sign() * disk_term.abs().sqrt()
        else:
            induced = induced + disk_term.sqrt()
        location = self._acting_location(air_velocity_body, axial, induced)
        wrench = Wrench.at_point(force, location, cg_body, moment)
        valid &= finite_rows(
            omega,
            density,
            air_velocity_body,
            cg_body,
            body_rate,
            induced,
            power,
            torque,
            wrench.force_body,
            wrench.moment_body,
        )
        mask = valid[:, None]
        return PropellerResult(
            Wrench(
                torch.where(mask, wrench.force_body, torch.nan),
                torch.where(mask, wrench.moment_body, torch.nan),
            ),
            torch.where(valid, power, torch.nan),
            torch.where(valid, torque, torch.nan),
            torch.where(valid, induced, torch.nan),
            valid,
        )

    def _acting_location(
        self, air_velocity_body: Tensor, axial: Tensor, induced: Tensor
    ) -> Tensor:
        if self.p_factor is None or self.disk_frame is None:
            return self.location
        # JSBSim uses disk-local inflow components, then offsets structural Y/Z.
        lateral = (air_velocity_body * self.disk_frame[..., 1]).sum(-1)
        vertical = (air_velocity_body * self.disk_frame[..., 2]).sum(-1)
        crossflow = torch.hypot(lateral, vertical)
        angle = torch.atan2(crossflow, axial + induced)
        scale = (
            self.spin
            * self.p_factor
            * angle
            / torch.where(crossflow > 0, crossflow, 1.0)
        )
        shift = torch.stack(
            (torch.zeros_like(axial), scale * vertical, -scale * lateral), -1
        )
        return self.location + shift
