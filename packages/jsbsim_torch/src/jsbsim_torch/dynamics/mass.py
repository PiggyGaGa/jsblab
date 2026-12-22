"""General mass composition and full inertia tensors (FDM-002/010).

Locations are FRD about one fixed body datum. Component inertias are expressed
in FRD about each component's OWN CG. This computes instantaneous properties;
it does not implement fuel flow, mass-flux forces or moving-CG propagation.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..profiling import physics_phase


def aggregate_components(masses, locations, inertias):
    """Pure parallel-axis kernel; caller validates domains/metadata (BKE-031).

    Used by cold MassProperties construction and validated stage providers.
    No cloning, host checks, eigensolve or silent projection occurs here.
    """
    return aggregate_with_offsets(masses, locations, inertias)[:3]


def aggregate_with_offsets(masses, locations, inertias, *, identity=None):
    """Also return the current CG arms and unit-mass parallel-axis tensors."""
    mass = masses.sum(-1)
    cg = (masses[..., None] * locations).sum(1) / mass[:, None]
    arm = locations - cg[:, None, :]
    if identity is None:
        identity = torch.eye(3, device=masses.device, dtype=masses.dtype)
    shift = (
        arm.square().sum(-1)[..., None, None] * identity
        - arm[..., :, None] * arm[..., None, :]
    )
    inertia = (inertias + masses[..., None, None] * shift).sum(1)
    return mass, cg, inertia, arm, shift


@dataclass
class MassPropertiesSample:
    """Stage-only properties for fixed-distribution, co-moving mass removal.

    Construction is internal to validated providers, not cold input validation.
    cg_dot is body-datum CG relabeling speed, not an internal material velocity.
    Removed material carries its local momentum; inertia_dot flux cancels from
    the angular equation. Do not use this contract for arbitrary moving loads.
    """

    mass: Tensor
    cg_body: Tensor
    inertia: Tensor
    cg_dot: Tensor
    mass_dot: Tensor
    inertia_dot: Tensor
    valid: Tensor

    @physics_phase("Mass fallback", kernel=True)
    def safe(self, base):
        """Finite fallback per invalid row for runtime quarantine, not repair."""
        return MassPropertiesSample(
            torch.where(self.valid, self.mass, base.mass),
            torch.where(self.valid[:, None], self.cg_body, base.cg_body),
            torch.where(self.valid[:, None, None], self.inertia, base.inertia),
            torch.where(self.valid[:, None], self.cg_dot, 0.0),
            torch.where(self.valid, self.mass_dot, 0.0),
            torch.where(self.valid[:, None, None], self.inertia_dot, 0.0),
            self.valid,
        )


@dataclass
class MassProperties:
    mass: Tensor
    cg_body: Tensor
    inertia: Tensor

    def __post_init__(self):
        n = self.mass.shape[0] if self.mass.ndim == 1 else -1
        if n < 1 or self.cg_body.shape != (n, 3) or self.inertia.shape != (n, 3, 3):
            raise ValueError("Mass, CG, inertia require shapes [N], [N,3], [N,3,3]")
        for value in (self.mass, self.cg_body, self.inertia):
            if value.dtype not in (torch.float32, torch.float64):
                raise TypeError("Mass properties require float32 or float64")
            if value.device != self.mass.device or value.dtype != self.mass.dtype:
                raise ValueError("Mass properties must share device and dtype")
            if not bool(torch.isfinite(value).all()):
                raise ValueError("Mass properties must be finite")
        if not bool((self.mass > 0).all()):
            raise ValueError("Mass must be positive")
        tol = 32 * torch.finfo(self.mass.dtype).eps
        scale = self.inertia.abs().amax(dim=(-2, -1))
        asymmetry = (
            (self.inertia - self.inertia.transpose(-1, -2)).abs().amax(dim=(-2, -1))
        )
        if not bool((asymmetry <= tol * scale).all()):
            raise ValueError("Inertia must be symmetric")
        # Canonicalize symmetry within the declared relative roundoff tolerance.
        self.inertia = 0.5 * self.inertia + 0.5 * self.inertia.transpose(-1, -2)
        eigenvalues = torch.linalg.eigvalsh(self.inertia)
        if not bool((eigenvalues > 0).all()):
            raise ValueError("Inertia must be positive definite")
        if not bool(
            (eigenvalues[:, 2] <= eigenvalues[:, :2].sum(-1) * (1 + tol)).all()
        ):
            raise ValueError("Principal moments must satisfy the triangle inequality")
        self.mass = self.mass.detach().clone()
        self.cg_body = self.cg_body.detach().clone()
        self.inertia = self.inertia.detach().clone()

    @classmethod
    def from_components(cls, masses: Tensor, locations: Tensor, inertias: Tensor):
        """Vectorized parallel-axis aggregation over K components, [N,K,...]."""
        if masses.ndim != 2 or masses.shape[1] < 1:
            raise ValueError("Component masses require shape [N,K], K >= 1")
        n, k = masses.shape
        if locations.shape != (n, k, 3) or inertias.shape != (n, k, 3, 3):
            raise ValueError("Component locations/inertias have incompatible shapes")
        for value in (masses, locations, inertias):
            if value.device != masses.device or value.dtype != masses.dtype:
                raise ValueError("Components must share device and dtype")
            if value.dtype not in (torch.float32, torch.float64) or not bool(
                torch.isfinite(value).all()
            ):
                raise ValueError("Component properties must be finite float tensors")
        if not bool((masses >= 0).all()) or not bool((masses.sum(-1) > 0).all()):
            raise ValueError(
                "Component masses must be nonnegative with positive totals"
            )
        tol = 32 * torch.finfo(masses.dtype).eps
        scale = inertias.abs().amax(dim=(-2, -1))
        asymmetry = (inertias - inertias.transpose(-1, -2)).abs().amax(dim=(-2, -1))
        if not bool((asymmetry <= tol * scale).all()):
            raise ValueError("Component inertias must be symmetric")
        inertias = 0.5 * inertias + 0.5 * inertias.transpose(-1, -2)
        eigenvalues = torch.linalg.eigvalsh(inertias)
        if not bool((eigenvalues >= 0).all()):
            raise ValueError("Component inertias must be positive semidefinite")
        if not bool(
            (eigenvalues[..., 2] <= eigenvalues[..., :2].sum(-1) + tol * scale).all()
        ):
            raise ValueError(
                "Component principal moments must satisfy the triangle inequality"
            )
        if not bool(((masses > 0) | (scale == 0)).all()):
            raise ValueError(
                "Zero-mass components cannot have nonzero intrinsic inertia"
            )
        mass, cg, inertia = aggregate_components(masses, locations, inertias)
        return cls(mass, cg, inertia)
