"""Compliant point/skid contact, not a wheel or constraint solver (BKE-028)."""

from dataclasses import dataclass

import torch

from ..math._checks import parameter, tensor
from ..math.rotation import inverse_rotate, rotate
from .effectors import sum_point_forces
from .state import Wrench
from .terrain import PlaneSurface


@dataclass
class ContactResult:
    wrench: Wrench
    signed_distance: torch.Tensor
    penetration: torch.Tensor
    normal_load: torch.Tensor
    force_body_points: torch.Tensor
    tangent_velocity_ned: torch.Tensor
    in_contact: torch.Tensor
    valid: torch.Tensor


class PointContact:
    """K fixed body-datum points against one translating plane per environment.

    Parameters are SI tensors: points [N,K,3], stiffness/damping/friction/
    slip_speed [N,K]. Normal load is max(k*penetration-c*normal_velocity,0)
    only below the plane. Tangential friction is a smooth Coulomb approximation
    -mu*load*v_t/hypot(|v_t|,slip_speed). No static sticking is promised.
    """

    def __init__(self, points_body, stiffness, damping, friction, slip_speed, surface):
        self._points = parameter(points_body)
        if (
            self._points.ndim != 3
            or self._points.shape[0] < 1
            or self._points.shape[1] < 1
            or self._points.shape[2] != 3
        ):
            raise ValueError("Contact points require [N,K,3], N,K >= 1")
        self.num_envs, self.num_points = self._points.shape[:2]
        shape = (self.num_envs, self.num_points)
        self._stiffness, self._damping, self._friction, self._slip_speed = (
            parameter(value, shape=shape, reference=self._points)
            for value in (stiffness, damping, friction, slip_speed)
        )
        if not bool(
            (
                (self._stiffness > 0)
                & (self._damping >= 0)
                & (self._friction >= 0)
                & (self._slip_speed > 0)
            ).all()
        ):
            raise ValueError(
                "Need positive stiffness/slip speed and nonnegative damping/friction"
            )
        if not isinstance(surface, PlaneSurface) or surface.num_envs != self.num_envs:
            raise ValueError("Contact requires a matching batched PlaneSurface")
        # Check metadata without evaluating dynamics or storing borrowed tensors.
        tensor(surface._point, (self.num_envs, 3), self._points, "Surface")
        self.surface = surface

    def evaluate(self, state, cg_body, time):
        """Pure RK-stage wrench and owned diagnostics; invalid rows return NaN.

        position_ned is the CG position. Point and CG body coordinates share a
        datum. Ground-relative point velocity includes omega x (point-CG).
        No wind term belongs here. All K points contribute before CG transfer.
        """
        tensor(state.data, (self.num_envs, state.data.shape[1]), self._points, "State")
        tensor(cg_body, (self.num_envs, 3), self._points, "CG")
        tensor(time, (self.num_envs,), self._points, "Time")
        arm = self._points - cg_body[:, None, :]
        q = state.quaternion[:, None, :]
        position = state.position_ned[:, None, :] + rotate(q, arm)
        surface = self.surface.sample(position, time)
        velocity_body = state.velocity_body[:, None, :] + torch.linalg.cross(
            state.omega_body[:, None, :].expand_as(arm), arm
        )
        relative = rotate(q, velocity_body) - surface.velocity_ned
        normal_speed = (relative * surface.normal_ned).sum(-1)
        tangent = relative - normal_speed[..., None] * surface.normal_ned
        penetration = (-surface.signed_distance).clamp_min(0)
        trial_load = self._stiffness * penetration - self._damping * normal_speed
        load = torch.where(surface.signed_distance < 0, trial_load.clamp_min(0), 0.0)
        # Public hypot avoids squaring overflow/underflow in the slip norm.
        speed = torch.hypot(
            torch.hypot(tangent[..., 0], tangent[..., 1]), tangent[..., 2]
        )
        direction = tangent / torch.hypot(speed, self._slip_speed)[..., None]
        force_ned = load[..., None] * (
            surface.normal_ned - self._friction[..., None] * direction
        )
        force_body = inverse_rotate(q, force_ned)
        wrench = sum_point_forces(force_body, self._points, cg_body)
        valid = torch.isfinite(state.data[:, :13]).all(-1) & torch.isfinite(
            cg_body
        ).all(-1)
        valid = valid & surface.valid.all(-1) & torch.isfinite(trial_load).all(-1)
        valid = valid & torch.isfinite(tangent).all(dim=(-1, -2))
        valid = valid & torch.isfinite(speed).all(-1)
        valid = (
            valid
            & torch.isfinite(wrench.force_body).all(-1)
            & torch.isfinite(wrench.moment_body).all(-1)
        )

        def scalar(value):
            return torch.where(valid[:, None], value, torch.nan)

        def vector(value):
            return torch.where(valid[:, None, None], value, torch.nan)

        wrench = Wrench(
            torch.where(valid[:, None], wrench.force_body, torch.nan),
            torch.where(valid[:, None], wrench.moment_body, torch.nan),
        )
        return ContactResult(
            wrench,
            scalar(surface.signed_distance),
            scalar(penetration),
            scalar(load),
            vector(force_body),
            vector(tangent),
            valid[:, None] & (surface.signed_distance < 0),
            valid,
        )
