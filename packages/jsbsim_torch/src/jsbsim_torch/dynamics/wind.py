"""Pure NED wind profiles and explicit Gaussian gust memory (BKE-021).

These do not own a clock or RNG. Gaussian gusts are OU disturbances, not a
Dryden/von Karman or MIL specification compatibility claim.
"""

import math

import torch

from ..math._checks import parameter, tensor


class WindField:
    """Per-environment steady NED vector with optional power-law horizontal shear."""

    def __init__(
        self, velocity_ned, reference_height=None, exponent=None, minimum_height=None
    ):
        self.velocity = parameter(velocity_ned, label="Wind velocity")
        if (
            self.velocity.ndim != 2
            or self.velocity.shape[1] != 3
            or self.velocity.shape[0] < 1
        ):
            raise ValueError("Wind velocity requires [N,3]")
        n = self.velocity.shape[0]
        if reference_height is None and exponent is None and minimum_height is None:
            self._profile = None
        else:
            values = [
                parameter(v, shape=(n,), reference=self.velocity)
                for v in (reference_height, exponent, minimum_height)
            ]
            height, power, floor = values
            if not bool(
                ((height > 0) & (power >= 0) & (floor > 0) & (floor <= height)).all()
            ):
                raise ValueError(
                    "Wind shear needs height>0, exponent>=0 and 0<minimum_height<=reference_height"
                )
            self._profile = values

    def __call__(self, height_agl, time):
        tensor(height_agl, (self.velocity.shape[0],), self.velocity)
        tensor(time, height_agl.shape, self.velocity)
        return self._evaluate(height_agl, time)

    def sample_points(self, height_agl, time):
        """Evaluate a batch of spatial samples per environment, [N,K,3]."""
        if height_agl.ndim != 2 or height_agl.shape[0] != self.velocity.shape[0]:
            raise ValueError("Wind point heights require [N,K]")
        tensor(height_agl, height_agl.shape, self.velocity)
        tensor(time, (self.velocity.shape[0],), self.velocity)
        return self._evaluate(height_agl, time[:, None])

    def _evaluate(self, height_agl, time):
        velocity = self.velocity if height_agl.ndim == 1 else self.velocity[:, None]
        if self._profile is not None:
            height, power, floor = self._profile
            if height_agl.ndim == 2:
                height, power, floor = height[:, None], power[:, None], floor[:, None]
            factor = (torch.maximum(height_agl, floor) / height).pow(power)
            velocity = torch.cat(
                (
                    velocity[..., :2] * factor[..., None],
                    velocity[..., 2:].expand(*height_agl.shape, 1),
                ),
                -1,
            )
        valid = torch.isfinite(height_agl) & (height_agl >= 0) & torch.isfinite(time)
        return torch.where(valid[..., None], velocity, torch.nan)


class CosineGust:
    """NED amplitude vector, absolute start time, cosine rise/hold/fall in seconds."""

    def __init__(self, amplitude_ned, start, rise, hold, fall):
        self.amplitude = parameter(amplitude_ned)
        if (
            self.amplitude.ndim != 2
            or self.amplitude.shape[1] != 3
            or self.amplitude.shape[0] < 1
        ):
            raise ValueError("Gust amplitude requires [N,3]")
        self.start, self.rise, self.hold, self.fall = [
            parameter(v, shape=(self.amplitude.shape[0],), reference=self.amplitude)
            for v in (start, rise, hold, fall)
        ]
        if not bool(
            (
                (self.start >= 0) & (self.rise > 0) & (self.hold >= 0) & (self.fall > 0)
            ).all()
        ):
            raise ValueError(
                "Gust start/hold must be nonnegative and rise/fall positive"
            )

    def __call__(self, time):
        tensor(time, self.start.shape, self.start)
        elapsed = time - self.start
        rising = 0.5 * (1 - torch.cos(math.pi * (elapsed / self.rise).clamp(0, 1)))
        falling = 0.5 * (
            1
            + torch.cos(
                math.pi * ((elapsed - self.rise - self.hold) / self.fall).clamp(0, 1)
            )
        )
        factor = torch.where(elapsed < self.rise, rising, falling)
        return torch.where(
            torch.isfinite(time[:, None]), self.amplitude * factor[:, None], torch.nan
        )


class GaussianGust:
    """Exact OU transition for a held interval, with caller-supplied N(0,1) input."""

    def __init__(self, time_constant, standard_deviation):
        self.tau = parameter(time_constant)
        if self.tau.ndim != 2 or self.tau.shape[1] != 3 or self.tau.shape[0] < 1:
            raise ValueError("Gaussian gust parameters require [N,3]")
        self.sigma = parameter(
            standard_deviation, shape=self.tau.shape, reference=self.tau
        )
        if not bool(((self.tau > 0) & (self.sigma >= 0)).all()):
            raise ValueError("Gust tau must be positive and deviation nonnegative")

    def advance(self, memory, innovation, dt):
        tensor(memory, self.tau.shape, self.tau)
        tensor(innovation, self.tau.shape, self.tau)
        if isinstance(dt, torch.Tensor):
            tensor(dt, (self.tau.shape[0],), self.tau)
            valid = torch.isfinite(dt) & (dt >= 0)
            interval = dt[:, None]
        else:
            if not math.isfinite(dt) or dt < 0:
                raise ValueError("Gust interval must be nonnegative and finite")
            interval, valid = (
                dt,
                torch.ones(self.tau.shape[0], device=self.tau.device, dtype=torch.bool),
            )
        decay = torch.exp(-interval / self.tau)
        value = (
            decay * memory
            + self.sigma
            * torch.sqrt(-torch.expm1(-2 * interval / self.tau))
            * innovation
        )
        return torch.where(valid[:, None], value, torch.nan)
