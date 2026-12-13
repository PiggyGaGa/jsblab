"""Batched fixed-distribution fuel, capacity and co-moving mass loss (BKE-030/031)."""

import math
from dataclasses import dataclass

import torch

from ..math._checks import parameter, tensor
from .mass import MassPropertiesSample, aggregate_components


@dataclass
class FuelFlow:
    rate: torch.Tensor
    starved: torch.Tensor
    valid: torch.Tensor


@dataclass
class FuelRefill:
    contents: torch.Tensor
    accepted: torch.Tensor
    rejected: torch.Tensor
    valid: torch.Tensor


class FuelTankBank:
    """K independent reservoirs per row; kg, m and specific inertia in m^2.

    Tank dry structure belongs to base MassProperties. Fuel locations and
    specific inertia stay fixed; fuel mass is explicit common runtime state.
    Positive demand removes material co-moving with its local rigid-body field.
    No engine efficiency, fuel density, allocation, slosh, pipe or nozzle law.
    """

    def __init__(self, capacity, unusable, locations_body, specific_inertia):
        self._capacity = parameter(capacity)
        if self._capacity.ndim != 2 or min(self._capacity.shape) < 1:
            raise ValueError("Fuel capacity requires [N,K], N,K >= 1")
        self.num_envs, self.num_tanks = self._capacity.shape
        self._unusable = parameter(
            unusable, shape=self._capacity.shape, reference=self._capacity
        )
        self._locations = parameter(
            locations_body, shape=(*self._capacity.shape, 3), reference=self._capacity
        )
        inertia = parameter(
            specific_inertia,
            shape=(*self._capacity.shape, 3, 3),
            reference=self._capacity,
        )
        if not bool(
            (
                (self._capacity > 0)
                & (self._unusable >= 0)
                & (self._unusable <= self._capacity)
            ).all()
        ):
            raise ValueError("Need positive capacity and 0 <= unusable <= capacity")
        tol = 32 * torch.finfo(inertia.dtype).eps
        scale = inertia.abs().amax(dim=(-1, -2))
        if not bool(
            (
                (inertia - inertia.transpose(-1, -2)).abs().amax(dim=(-1, -2))
                <= tol * scale
            ).all()
        ):
            raise ValueError("Specific inertia must be symmetric")
        self._specific = 0.5 * inertia + 0.5 * inertia.transpose(-1, -2)
        eigenvalues = torch.linalg.eigvalsh(self._specific)
        if not bool(
            (
                (eigenvalues >= 0).all(-1)
                & (eigenvalues[..., 2] <= eigenvalues[..., :2].sum(-1) + tol * scale)
            ).all()
        ):
            raise ValueError(
                "Specific inertia must be physical positive semidefinite (point tanks may be zero)"
            )

    @property
    def capacity(self):
        return self._capacity.clone()

    @property
    def unusable(self):
        return self._unusable.clone()

    def valid_contents(self, contents, *, roundoff=False):
        tensor(contents, self._capacity.shape, self._capacity, "Fuel contents")
        tolerance = (
            16 * torch.finfo(contents.dtype).eps * self._capacity if roundoff else 0.0
        )
        return (
            torch.isfinite(contents)
            & (contents >= -tolerance)
            & (contents <= self._capacity + tolerance)
        ).all(-1)

    def canonical_contents(self, contents):
        """Only stage roundoff can be clamped; large errors remain NaN by row."""
        valid = self.valid_contents(contents, roundoff=True)
        return torch.where(
            valid[:, None], contents.clamp_min(0).minimum(self._capacity), torch.nan
        )

    def limit_flow(self, contents, requested_rate, dt):
        """Cap held kg/s demand so the next dt cannot consume unavailable fuel.

        Shortage is explicit. Invalid finite/domain inputs give NaN rates and
        false valid flags by environment, never negative demand or fuel creation.
        """
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Fuel flow interval must be positive and finite")
        valid = self.valid_contents(contents)
        tensor(requested_rate, self._capacity.shape, self._capacity, "Fuel demand")
        valid = valid & (torch.isfinite(requested_rate) & (requested_rate >= 0)).all(-1)
        available = (contents - self._unusable).clamp_min(0)
        rate = requested_rate.minimum(available / dt)
        valid = valid & torch.isfinite(rate).all(-1)
        return FuelFlow(
            torch.where(valid[:, None], rate, torch.nan),
            valid[:, None] & (rate < requested_rate),
            valid,
        )

    def refill(self, contents, amount):
        """Pure bounded cold/reset-boundary refill; no flight momentum model."""
        valid = self.valid_contents(contents)
        tensor(amount, self._capacity.shape, self._capacity, "Refill amount")
        valid = valid & (torch.isfinite(amount) & (amount >= 0)).all(-1)
        accepted = amount.minimum(self._capacity - contents)
        result = contents + accepted
        return FuelRefill(
            *(
                torch.where(valid[:, None], value, torch.nan)
                for value in (result, accepted, amount - accepted)
            ),
            valid,
        )

    def sample_mass(self, contents, rate, base):
        """Pure gross mass/CG/inertia and their rates; no host validation in RK.

        Fixed specific inertia plus parallel-axis transport reuses the core
        mass kernel. Positive dry inertia + nonnegative fuel guarantees positive
        gross inertia mathematically; overflow/domain defects stay invalid.
        """
        valid = self.valid_contents(contents, roundoff=True)
        tensor(rate, self._capacity.shape, self._capacity, "Held fuel rate")
        for value, shape in (
            (base.mass, (self.num_envs,)),
            (base.cg_body, (self.num_envs, 3)),
            (base.inertia, (self.num_envs, 3, 3)),
        ):
            tensor(value, shape, self._capacity, "Base mass")
        valid = valid & (torch.isfinite(rate) & (rate >= 0)).all(-1)
        fuel = contents.clamp_min(0).minimum(self._capacity)
        masses = torch.cat((base.mass[:, None], fuel), 1)
        locations = torch.cat((base.cg_body[:, None], self._locations), 1)
        inertias = torch.cat(
            (base.inertia[:, None], fuel[..., None, None] * self._specific), 1
        )
        mass, cg, inertia = aggregate_components(masses, locations, inertias)
        mass_dot = -rate.sum(-1)
        arm = self._locations - cg[:, None]
        cg_dot = -(rate[..., None] * arm).sum(1) / mass[:, None]
        identity = torch.eye(3, device=fuel.device, dtype=fuel.dtype)
        shift = (
            arm.square().sum(-1)[..., None, None] * identity
            - arm[..., :, None] * arm[..., None, :]
        )
        inertia_dot = -(rate[..., None, None] * (self._specific + shift)).sum(1)
        valid = valid & torch.isfinite(mass) & (mass > 0) & torch.isfinite(cg).all(-1)
        valid = (
            valid
            & torch.isfinite(inertia).all(dim=(-1, -2))
            & torch.isfinite(cg_dot).all(-1)
        )
        valid = (
            valid
            & torch.isfinite(mass_dot)
            & torch.isfinite(inertia_dot).all(dim=(-1, -2))
        )

        def mask(value):
            return torch.where(
                valid.reshape(self.num_envs, *([1] * (value.ndim - 1))),
                value,
                torch.nan,
            )

        return MassPropertiesSample(
            *(
                mask(value)
                for value in (mass, cg, inertia, cg_dot, mass_dot, inertia_dot)
            ),
            valid,
        )
