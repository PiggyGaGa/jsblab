"""Explicit-state filters, PID, delay and nonlinear control helpers (BKE-024).

Call discrete advance ONLY at sampled boundaries, never from RK stages. Memory
and held outputs belong in SampledComponent slices so reset/snapshot cover them.
"""

import math

import torch

from ..math._checks import parameter, tensor


class LinearStateSpace:
    """Per-environment dx=A*x+B*u, y=C*x+D*u, with no owned dynamic state."""

    def __init__(self, a, b, c, d):
        self.a = parameter(a)
        if (
            self.a.ndim != 3
            or self.a.shape[0] < 1
            or self.a.shape[1] < 1
            or self.a.shape[1] != self.a.shape[2]
        ):
            raise ValueError("A requires [N,S,S], N/S positive")
        n, s, _ = self.a.shape
        if b.ndim != 3 or b.shape[:2] != (n, s) or b.shape[2] < 1:
            raise ValueError("B requires [N,S,A], A positive")
        if c.ndim != 3 or c.shape[0] != n or c.shape[2] != s or c.shape[1] < 1:
            raise ValueError("C requires [N,O,S], O positive")
        self.b = parameter(b, reference=self.a)
        self.c = parameter(c, reference=self.a)
        self.d = parameter(d, shape=(n, c.shape[1], b.shape[2]), reference=self.a)
        self.num_envs, self.state_size, self.input_size, self.output_size = (
            n,
            s,
            b.shape[2],
            c.shape[1],
        )

    def derivative(self, state, inputs):
        tensor(state, (self.num_envs, self.state_size), self.a)
        tensor(inputs, (self.num_envs, self.input_size), self.a)
        return (self.a @ state.unsqueeze(-1) + self.b @ inputs.unsqueeze(-1)).squeeze(
            -1
        )

    def output(self, state, inputs):
        tensor(state, (self.num_envs, self.state_size), self.a)
        tensor(inputs, (self.num_envs, self.input_size), self.a)
        return (self.c @ state.unsqueeze(-1) + self.d @ inputs.unsqueeze(-1)).squeeze(
            -1
        )

    def discretize(self, dt, *, method="zoh"):
        """Cold path using mature Torch matrix_exp/solve, no custom discretizer."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Discrete interval must be positive and finite")
        n, s, u = self.num_envs, self.state_size, self.input_size
        if method == "zoh":
            augmented = self.a.new_zeros((n, s + u, s + u))
            augmented[:, :s, :s], augmented[:, :s, s:] = self.a, self.b
            transition = torch.linalg.matrix_exp(dt * augmented)
            a, b = transition[:, :s, :s], transition[:, :s, s:]
            c, d = self.c, self.d
        elif method == "bilinear":
            identity = torch.eye(s, device=self.a.device, dtype=self.a.dtype).expand(
                n, s, s
            )
            inverse_action = torch.linalg.solve(identity - 0.5 * dt * self.a, identity)
            a = inverse_action @ (identity + 0.5 * dt * self.a)
            b = inverse_action @ (dt * self.b)
            c = self.c @ inverse_action
            d = self.d + 0.5 * (self.c @ b)
        else:
            raise ValueError("Discretization method must be zoh or bilinear")
        return DiscreteLinearSystem(a, b, c, d)


class DiscreteLinearSystem(LinearStateSpace):
    def advance(self, state, inputs):
        """Return x_next=A*x+B*u and y=C*x+D*u (pre-transition output)."""
        return self.derivative(state, inputs), self.output(state, inputs)


class PIDController:
    """Parallel PID with filtered finite-difference D and conditional integration.

    Explicit memory [previous_error, integral(error), filtered_error_rate], each
    [N,A]. Gains and limits are physical; no implicit normalized-action mapping.
    Initial derivative kick is caller-controlled via previous_error initial state.
    """

    def __init__(self, kp, ki, kd, derivative_time_constant, lower, upper):
        self.kp = parameter(kp)
        if self.kp.ndim != 2 or min(self.kp.shape) < 1:
            raise ValueError("PID parameters require [N,A]")
        self.ki, self.kd, self.tau, self.lower, self.upper = [
            parameter(v, shape=self.kp.shape, reference=self.kp)
            for v in (ki, kd, derivative_time_constant, lower, upper)
        ]
        if not bool(((self.tau >= 0) & (self.lower <= self.upper)).all()):
            raise ValueError("PID derivative tau must be nonnegative and lower<=upper")
        self.num_envs, self.width = self.kp.shape
        self.state_size = 3 * self.width

    def advance(self, memory, error, dt):
        tensor(memory, (self.num_envs, self.state_size), self.kp)
        tensor(error, self.kp.shape, self.kp)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("PID sample interval must be positive and finite")
        previous, integral, filtered = memory.split(self.width, -1)
        rate = (error - previous) / dt
        decay = torch.where(
            self.tau > 0, torch.exp(-dt / torch.where(self.tau > 0, self.tau, 1.0)), 0.0
        )
        filtered = decay * filtered + (1 - decay) * rate
        candidate = integral + dt * error
        raw = self.kp * error + self.ki * candidate + self.kd * filtered
        change = self.ki * error
        pushes_out = ((raw > self.upper) & (change > 0)) | (
            (raw < self.lower) & (change < 0)
        )
        integral = torch.where(pushes_out, integral, candidate)
        output = (self.kp * error + self.ki * integral + self.kd * filtered).clamp(
            self.lower, self.upper
        )
        valid = torch.isfinite(memory).all(-1) & torch.isfinite(error).all(-1)
        memory = torch.cat((error, integral, filtered), -1)
        return torch.where(valid[:, None], memory, torch.nan), torch.where(
            valid[:, None], output, torch.nan
        )


class DelayLine:
    """Pure L-sample delay; explicit prefilled history, oldest sample returned.

    No automatic backfill. L=0 is direct feedthrough; shape remains [N,0].
    """

    def __init__(self, width, delay_steps):
        if (
            type(width) is not int
            or width < 1
            or type(delay_steps) is not int
            or delay_steps < 0
        ):
            raise ValueError("Delay width must be positive and steps nonnegative")
        self.width, self.delay_steps = width, delay_steps
        self.state_size = width * delay_steps

    def advance(self, memory, value):
        if value.ndim != 2 or value.shape[1] != self.width:
            raise ValueError("Delay input requires [N,width]")
        tensor(memory, (value.shape[0], self.state_size), value)
        if not self.delay_steps:
            return memory.clone(), value.clone()
        history = memory.reshape(value.shape[0], self.delay_steps, self.width)
        output = history[:, -1].clone()
        next_memory = torch.cat((value[:, None], history[:, :-1]), 1).flatten(1)
        return next_memory, output


def deadband(value, width):
    """Symmetric dead zone, continuous at its edges; width must be >=0."""
    return torch.where(
        torch.isfinite(width) & (width >= 0),
        value.sign() * (value.abs() - width).clamp_min(0),
        torch.nan,
    )


def hysteresis(value, previous, lower, upper, low_value, high_value):
    """Schmitt relay with explicit previous output; retain memory within band."""
    valid = (lower < upper) & torch.isfinite(value) & torch.isfinite(previous)
    valid = (
        valid
        & torch.isfinite(lower)
        & torch.isfinite(upper)
        & torch.isfinite(low_value)
        & torch.isfinite(high_value)
    )
    output = torch.where(
        value >= upper, high_value, torch.where(value <= lower, low_value, previous)
    )
    return torch.where(valid, output, torch.nan)
