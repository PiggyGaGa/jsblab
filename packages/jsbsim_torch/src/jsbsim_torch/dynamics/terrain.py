"""Batched translating planes in fixed local NED (BKE-027, TST-330)."""

from dataclasses import dataclass

import torch

from ..math._checks import parameter, tensor


@dataclass
class PlaneSample:
    signed_distance: torch.Tensor
    normal_ned: torch.Tensor
    velocity_ned: torch.Tensor
    valid: torch.Tensor


class PlaneSurface:
    """One infinite plane per row; normal points from solid into free space.

    point_ned is a point on the plane at time zero. A constant translation
    velocity moves both the plane and its material; tangential velocity models
    a conveyor. No implicit clock, Earth frame, mesh or terrain-height coupling.
    """

    def __init__(self, point_ned, normal_ned, velocity_ned=None):
        self._point = parameter(point_ned)
        if (
            self._point.ndim != 2
            or self._point.shape[0] < 1
            or self._point.shape[1] != 3
        ):
            raise ValueError("Plane points require [N,3]")
        self._normal = parameter(
            normal_ned, shape=self._point.shape, reference=self._point
        )
        norm = torch.linalg.vector_norm(self._normal, dim=-1, keepdim=True)
        tolerance = 64 * torch.finfo(self._point.dtype).eps
        if not torch.allclose(
            norm, torch.ones_like(norm), atol=tolerance, rtol=tolerance
        ):
            raise ValueError(
                "Plane normals must be unit vectors pointing into free space"
            )
        self._normal = self._normal / norm
        self._velocity = (
            torch.zeros_like(self._point)
            if velocity_ned is None
            else parameter(velocity_ned, shape=self._point.shape, reference=self._point)
        )
        self.num_envs = self._point.shape[0]

    def sample(self, position_ned, time):
        """Query [N,K,3] points at absolute [N] seconds; positive distance is air.

        Invalid numeric queries return NaN fields and false valid flags per
        point. Shape/device/dtype errors raise. Returned fields own their data.
        """
        if (
            not isinstance(position_ned, torch.Tensor)
            or position_ned.ndim != 3
            or position_ned.shape[0] != self.num_envs
            or position_ned.shape[1] < 1
            or position_ned.shape[2] != 3
        ):
            raise ValueError("Surface queries require [N,K,3], K >= 1")
        tensor(position_ned, position_ned.shape, self._point)
        tensor(time, (self.num_envs,), self._point)
        point = self._point + self._velocity * time[:, None]
        normal = self._normal[:, None, :].expand_as(position_ned)
        velocity = self._velocity[:, None, :].expand_as(position_ned)
        distance = ((position_ned - point[:, None, :]) * normal).sum(-1)
        valid = torch.isfinite(position_ned).all(-1) & torch.isfinite(time)[:, None]
        valid = (
            valid & torch.isfinite(point).all(-1)[:, None] & torch.isfinite(distance)
        )
        return PlaneSample(
            torch.where(valid, distance, torch.nan),
            torch.where(valid[..., None], normal, torch.nan),
            torch.where(valid[..., None], velocity, torch.nan),
            valid,
        )
