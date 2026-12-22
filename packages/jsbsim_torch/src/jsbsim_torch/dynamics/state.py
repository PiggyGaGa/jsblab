"""One authoritative [N,13+S] state, including explicit subsystem states."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..math.rotation import to_matrix


@dataclass
class FlightState:
    """Position NED m, body ground velocity m/s, body->NED wxyz, body rate rad/s.

    Navigation is a fixed, nonrotating local frame. Position tracks the CG.
    With co-moving fuel removal, body velocity is the rigid material velocity
    field evaluated at instantaneous CG; CG position rate additionally has the
    body-datum cg_dot label velocity. Constant mass retains its original meaning.
    `systems` holds all model memory; force callbacks must have no hidden state.
    """

    data: Tensor

    def __post_init__(self):
        if self.data.ndim != 2 or self.data.shape[0] < 1 or self.data.shape[1] < 13:
            raise ValueError("FlightState requires shape [N,13+S], N >= 1")
        if self.data.dtype not in (torch.float32, torch.float64):
            raise TypeError("State dtype must be float32 or float64")

    @classmethod
    def zeros(
        cls, num_envs: int, *, num_systems: int = 0, device="cpu", dtype=torch.float32
    ):
        if (
            type(num_envs) is not int
            or num_envs < 1
            or type(num_systems) is not int
            or num_systems < 0
        ):
            raise ValueError(
                "num_envs must be positive and num_systems nonnegative integers"
            )
        data = torch.zeros((num_envs, 13 + num_systems), device=device, dtype=dtype)
        data[:, 6] = 1
        return cls(data)

    @property
    def position_ned(self):
        return self.data[:, :3]

    @property
    def velocity_body(self):
        return self.data[:, 3:6]

    @property
    def quaternion(self):
        return self.data[:, 6:10]

    @property
    def body_to_ned(self) -> Tensor:
        """Mutable states can be edited in place, so always read the current attitude."""
        return to_matrix(self.quaternion)

    @property
    def omega_body(self):
        return self.data[:, 10:13]

    @property
    def systems(self):
        return self.data[:, 13:]

    def clone(self):
        return FlightState(self.data.clone())


@dataclass
class Wrench:
    """Non-gravitational body force (N), moment about CG (N*m)."""

    force_body: Tensor
    moment_body: Tensor

    def __post_init__(self):
        if self.force_body.ndim != 2 or self.force_body.shape[-1] != 3:
            raise ValueError("Force must have shape [N,3]")
        if (
            self.moment_body.shape != self.force_body.shape
            or self.moment_body.device != self.force_body.device
            or self.moment_body.dtype != self.force_body.dtype
        ):
            raise ValueError("Force and moment must share shape, device and dtype")

    @classmethod
    def zeros_like(cls, state: FlightState):
        return cls(
            torch.zeros_like(state.position_ned), torch.zeros_like(state.position_ned)
        )

    @classmethod
    def at_point(
        cls,
        force_body: Tensor,
        point_body: Tensor,
        cg_body: Tensor,
        free_moment: Tensor | None = None,
    ):
        """Point and CG use body axes with one common datum, in metres."""
        moment = torch.linalg.cross(point_body - cg_body, force_body)
        if free_moment is not None:
            moment = moment + free_moment
        return cls(force_body, moment)

    def __add__(self, other):
        return Wrench(
            self.force_body + other.force_body, self.moment_body + other.moment_body
        )


@dataclass
class ModelOutput:
    """Pure stage evaluation: wrench and time derivatives for ALL system memory."""

    wrench: Wrench
    systems_dot: Tensor
