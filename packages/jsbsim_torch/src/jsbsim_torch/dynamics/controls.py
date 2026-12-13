"""Generic control components; all dynamic memory is supplied by the caller."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ..math.tables import Table1D


@dataclass(frozen=True)
class AerosurfaceScale:
    """FGGain mapping; extrapolates outside domain unless an explicit clip is used."""

    input_min: float = -1.0
    input_max: float = 1.0
    output_min: float = -1.0
    output_max: float = 1.0
    gain: float = 1.0
    zero_centered: bool = True

    def __post_init__(self):
        if not all(
            math.isfinite(x)
            for x in (
                self.input_min,
                self.input_max,
                self.output_min,
                self.output_max,
                self.gain,
            )
        ):
            raise ValueError("Surface scale parameters must be finite")
        if self.input_min >= self.input_max:
            raise ValueError("Surface input domain must increase")
        if self.zero_centered and not self.input_min < 0 < self.input_max:
            raise ValueError("Zero-centered input domain must straddle zero")

    def __call__(self, command: Tensor) -> Tensor:
        if self.zero_centered:
            value = torch.where(
                command >= 0,
                command * self.output_max / self.input_max,
                command * self.output_min / self.input_min,
            )
        else:
            value = self.output_min + (command - self.input_min) * (
                self.output_max - self.output_min
            ) / (self.input_max - self.input_min)
        return value * self.gain


def first_order_derivative(
    position: Tensor,
    command: Tensor,
    time_constant: Tensor,
    lower: Tensor,
    upper: Tensor,
    rate_limit: Tensor,
) -> Tensor:
    """ODE for explicit actuator states; validate tau>0/rate>0 at model build time.

    Parameter tensors broadcast over [N,A]. Invalid parameters propagate NaN
    instead of silently replacing a time constant or saturation bound.
    """
    valid = (time_constant > 0) & (rate_limit > 0) & (lower <= upper)
    valid = (
        valid
        & torch.isfinite(time_constant)
        & torch.isfinite(lower)
        & torch.isfinite(upper)
    )
    valid = valid & torch.isfinite(rate_limit)
    valid = valid & torch.isfinite(position) & torch.isfinite(command)
    target = torch.maximum(torch.minimum(command, upper), lower)
    derivative = ((target - position) / time_constant).clamp(-rate_limit, rate_limit)
    return torch.where(valid, derivative, torch.nan)


class FirstOrderActuatorBank:
    """Validated [N,A] continuous first-order actuators with caller-owned state.

    Commands and limits use the SAME physical units; tau is seconds, rate is
    state units/s. This reuses first_order_derivative, not FGActuator's discrete
    bilinear lag/history. Integration and reset belong to Simulation.
    """

    def __init__(
        self, time_constant: Tensor, lower: Tensor, upper: Tensor, rate_limit: Tensor
    ):
        if (
            not isinstance(time_constant, Tensor)
            or time_constant.ndim != 2
            or min(time_constant.shape) < 1
            or time_constant.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError(
                "Actuator parameters require nonempty float32/float64 [N,A]"
            )
        for value in (time_constant, lower, upper, rate_limit):
            if (
                not isinstance(value, Tensor)
                or value.shape != time_constant.shape
                or value.device != time_constant.device
                or value.dtype != time_constant.dtype
            ):
                raise ValueError("Actuator parameter shapes/device/dtype must match")
            if not bool(torch.isfinite(value).all()):
                raise ValueError("Actuator parameters must be finite")
        if not bool(((time_constant > 0) & (rate_limit > 0) & (lower <= upper)).all()):
            raise ValueError("Actuator tau/rate must be positive and lower <= upper")
        self._tau, self._lower, self._upper, self._rate = (
            value.detach().clone()
            for value in (time_constant, lower, upper, rate_limit)
        )
        self.num_envs, self.width = time_constant.shape

    def derivative(self, position: Tensor, command: Tensor) -> Tensor:
        for value in (position, command):
            if (
                not isinstance(value, Tensor)
                or value.shape != self._tau.shape
                or value.device != self._tau.device
                or value.dtype != self._tau.dtype
            ):
                raise ValueError(
                    "Actuator state/command must share parameter [N,A], device and dtype"
                )
        return first_order_derivative(
            position, command, self._tau, self._lower, self._upper, self._rate
        )


class KinematicActuator:
    """Piecewise constant travel rate with positive segment times (FGKinemat).

    Position and target are in physical units. No normalized-command scaling is
    implicit. Crossing several detents in one call is handled without per-row
    loops. Zero-duration transitions are explicitly outside this subset.
    """

    def __init__(self, positions: Tensor, transition_times: Tensor):
        if (
            positions.ndim != 1
            or positions.numel() < 2
            or transition_times.shape != positions.shape
        ):
            raise ValueError(
                "Kinematic positions/times require equal vectors of length >= 2"
            )
        if (
            transition_times.device != positions.device
            or transition_times.dtype != positions.dtype
        ):
            raise ValueError("Kinematic positions/times must share device/dtype")
        if not bool(torch.isfinite(transition_times).all()) or not bool(
            (transition_times[1:] > 0).all()
        ):
            raise ValueError("Segment transition times must be finite and positive")
        if transition_times[0].item() != 0:
            raise ValueError("First detent transition time must be zero")
        elapsed = torch.cumsum(transition_times, dim=0)
        self._to_time = Table1D(positions, elapsed)
        self._to_position = Table1D(elapsed, positions)

    def advance(self, position: Tensor, target: Tensor, dt: float) -> Tensor:
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("Kinematic dt must be finite and nonnegative")
        current, goal = self._to_time(position), self._to_time(target)
        return self._to_position(current + (goal - current).clamp(-dt, dt))
