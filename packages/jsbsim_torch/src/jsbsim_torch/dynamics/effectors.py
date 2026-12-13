"""Generic point-force aggregation and fixed-axis effectors (FDM-001/005/008).

Inputs are physical forces/torques, not policy actions. There is no aircraft,
motor law, allocation solver, clipping or implicit reaction-torque convention.
"""

import torch
from torch import Tensor

from .state import Wrench


def _array(value):
    if (
        not isinstance(value, Tensor)
        or value.ndim != 3
        or value.shape[0] < 1
        or value.shape[1] < 1
        or value.shape[2] != 3
    ):
        raise ValueError("Force/geometry arrays require shape [N,K,3] with N,K >= 1")
    if value.dtype not in (torch.float32, torch.float64):
        raise TypeError("Physical arrays require float32/float64")


def _matching(value, shape, reference):
    if (
        not isinstance(value, Tensor)
        or value.shape != shape
        or value.device != reference.device
        or value.dtype != reference.dtype
    ):
        raise ValueError(f"Expected {shape} on geometry device/dtype")


def sum_point_forces(
    force_body: Tensor,
    points_body: Tensor,
    cg_body: Tensor,
    free_moments_body: Tensor | None = None,
) -> Wrench:
    """Sum [N,K,3] forces and FREE moments about each point, then shift to CG.

    Positions use one common body datum in metres. If moments already include
    point-to-CG transfer, do not pass them as free moments and transfer twice.
    Nonfinite inputs propagate; the runtime can quarantine the affected row.
    """
    _array(force_body)
    _matching(points_body, force_body.shape, force_body)
    _matching(cg_body, (force_body.shape[0], 3), force_body)
    moments = torch.linalg.cross(points_body - cg_body[:, None, :], force_body)
    if free_moments_body is not None:
        _matching(free_moments_body, force_body.shape, force_body)
        moments = moments + free_moments_body
    return Wrench(force_body.sum(dim=1), moments.sum(dim=1))


class ThrustArray:
    """Static per-environment geometry for K arbitrary directed force elements.

    Positive force and axial moment follow the supplied unit axis/right-hand
    rule. Signed thrust is allowed algebraically; its physical envelope belongs
    to the caller's propulsion model. Gyroscopic or other free vector moments
    can instead use sum_point_forces directly.
    """

    def __init__(self, axes_body: Tensor, points_body: Tensor):
        _array(axes_body)
        _matching(points_body, axes_body.shape, axes_body)
        if not bool(torch.isfinite(axes_body).all()) or not bool(
            torch.isfinite(points_body).all()
        ):
            raise ValueError("Effector geometry must be finite")
        norm = torch.linalg.vector_norm(axes_body, dim=-1, keepdim=True)
        tolerance = 64 * torch.finfo(axes_body.dtype).eps
        if not torch.allclose(
            norm, torch.ones_like(norm), atol=tolerance, rtol=tolerance
        ):
            raise ValueError("Effector axes must be unit vectors")
        self._axes = (axes_body / norm).detach().clone()
        self._points = points_body.detach().clone()
        self.num_envs, self.num_effectors = axes_body.shape[:2]

    def evaluate(
        self, thrust: Tensor, cg_body: Tensor, axial_moments: Tensor | None = None
    ) -> Wrench:
        """Actual thrust [N,K] N and independent axial free moments [N,K] N*m."""
        shape = (self.num_envs, self.num_effectors)
        _matching(thrust, shape, self._axes)
        _matching(cg_body, (self.num_envs, 3), self._axes)
        free = None
        if axial_moments is not None:
            _matching(axial_moments, shape, self._axes)
            free = self._axes * axial_moments[..., None]
        return sum_point_forces(
            self._axes * thrust[..., None], self._points, cg_body, free
        )

    def allocation_matrix(
        self, cg_body: Tensor, torque_per_thrust: Tensor | None = None
    ) -> Tensor:
        """Return [N,6,K], rows [Fx,Fy,Fz,Mx,My,Mz], for a fixed instantaneous CG.

        An optional signed torque/force gain has units metres and is a supplied
        linear approximation, not an inferred propeller law. No inverse, solver
        or feasibility guarantee is implemented; use mature Torch solvers when
        a controller needs unconstrained linear algebra. Recompute after CG moves.
        """
        _matching(cg_body, (self.num_envs, 3), self._axes)
        moment = torch.linalg.cross(self._points - cg_body[:, None, :], self._axes)
        if torque_per_thrust is not None:
            _matching(
                torque_per_thrust, (self.num_envs, self.num_effectors), self._axes
            )
            moment = moment + self._axes * torque_per_thrust[..., None]
        return torch.cat((self._axes, moment), dim=-1).transpose(1, 2).contiguous()
