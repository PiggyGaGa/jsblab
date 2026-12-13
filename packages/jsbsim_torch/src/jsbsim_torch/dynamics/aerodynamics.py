"""Generic coefficient-to-wrench boundary (FDM-004); no aircraft coefficients."""

import torch
from torch import Tensor

from ..math.rotation import wind_to_body
from .state import Wrench


def coefficient_wrench(
    dynamic_pressure: Tensor,
    area: Tensor,
    reference_lengths: Tensor,
    force_coefficients: Tensor,
    moment_coefficients: Tensor,
    alpha: Tensor,
    beta: Tensor,
    reference_point_body: Tensor,
    cg_body: Tensor,
) -> Wrench:
    """CD/CY/CL in wind axes; Cl/Cm/Cn in BODY axes, about reference point.

    SI: pressure Pa, area m², lengths [span,chord,span] m. Drag/lift coefficients
    are positive aft/up; returned force is FRD. Callers explicitly convert any
    stability/wind-axis moment coefficients before this boundary.
    """
    n = dynamic_pressure.shape[0] if dynamic_pressure.ndim == 1 else -1
    for value, shape in (
        (area, (n,)),
        (reference_lengths, (n, 3)),
        (force_coefficients, (n, 3)),
        (moment_coefficients, (n, 3)),
        (alpha, (n,)),
        (beta, (n,)),
        (reference_point_body, (n, 3)),
        (cg_body, (n, 3)),
    ):
        if (
            value.shape != shape
            or value.device != dynamic_pressure.device
            or value.dtype != dynamic_pressure.dtype
        ):
            raise ValueError("Aerodynamic inputs must share batch, device and dtype")
    signed_coeff = torch.stack(
        (
            -force_coefficients[:, 0],
            force_coefficients[:, 1],
            -force_coefficients[:, 2],
        ),
        -1,
    )
    force_wind = dynamic_pressure[:, None] * area[:, None] * signed_coeff
    force_body = (wind_to_body(alpha, beta) @ force_wind.unsqueeze(-1)).squeeze(-1)
    moments = (
        dynamic_pressure[:, None]
        * area[:, None]
        * reference_lengths
        * moment_coefficients
    )
    valid = (area > 0) & (reference_lengths > 0).all(-1) & (dynamic_pressure >= 0)
    force_body = torch.where(valid[:, None], force_body, torch.nan)
    moments = torch.where(valid[:, None], moments, torch.nan)
    return Wrench.at_point(force_body, reference_point_body, cg_body, moments)
