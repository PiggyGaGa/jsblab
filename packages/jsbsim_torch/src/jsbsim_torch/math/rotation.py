"""FRD body -> local NED, Hamilton quaternions [w,x,y,z] (NUM-002/003/004).

Positive roll/pitch/yaw follow right-hand rotations about FRD axes. Rotations
map column vectors actively. Invalid quaternion norms propagate NaN so the
runtime can quarantine the affected row; they are never replaced by identity.
"""

import torch
from torch import Tensor


def normalize_quaternion(q: Tensor) -> Tensor:
    if q.shape[-1] != 4:
        raise ValueError("Quaternion last dimension must be 4")
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    denominator = torch.where(norm > torch.finfo(q.dtype).eps, norm, torch.nan)
    return q / denominator


def conjugate(q: Tensor) -> Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def multiply(a: Tensor, b: Tensor) -> Tensor:
    """Hamilton product; R(a*b) = R(a) @ R(b)."""
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat(
        (
            aw * bw - (av * bv).sum(-1, keepdim=True),
            aw * bv + bw * av + torch.linalg.cross(av, bv),
        ),
        dim=-1,
    )


def quaternion_derivative(q: Tensor, omega_body: Tensor) -> Tensor:
    """Body angular velocity relative to the fixed navigation frame, rad/s."""
    pure = torch.cat((torch.zeros_like(omega_body[..., :1]), omega_body), dim=-1)
    return 0.5 * multiply(q, pure)


def from_euler(euler: Tensor) -> Tensor:
    """Roll, pitch, yaw (rad), R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = (euler * 0.5).unbind(-1)
    cr, sr, cp, sp, cy, sy = r.cos(), r.sin(), p.cos(), p.sin(), y.cos(), y.sin()
    return torch.stack(
        (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ),
        dim=-1,
    )


def to_matrix(q: Tensor) -> Tensor:
    w, x, y, z = normalize_quaternion(q).unbind(-1)
    # Evaluate each triple together. Opposite off-diagonal entries use the
    # same two products with opposite signs, even for non-unit inputs.
    xx, yy, zz = x * x, y * y, z * z
    diagonal = 1 - 2 * torch.stack((yy + zz, xx + zz, xx + yy), -1)
    products = torch.stack((x * y, x * z, y * z), -1)
    cross = w.unsqueeze(-1) * torch.stack((z, y, x), -1)
    r00, r11, r22 = diagonal.unbind(-1)
    r01, r20, r12 = (2 * (products - cross)).unbind(-1)
    r10, r02, r21 = (2 * (products + cross)).unbind(-1)
    return torch.stack(
        (r00, r01, r02, r10, r11, r12, r20, r21, r22),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


def apply_matrix(matrix: Tensor, vector: Tensor) -> Tensor:
    """Apply an already computed rotation to a batch of column vectors."""
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def rotate(q: Tensor, vector_body: Tensor) -> Tensor:
    return apply_matrix(to_matrix(q), vector_body)


def inverse_rotate(q: Tensor, vector_ned: Tensor) -> Tensor:
    return apply_matrix(to_matrix(q).transpose(-1, -2), vector_ned)


def to_euler(q: Tensor) -> Tensor:
    r = to_matrix(q)
    return torch.stack(
        (
            torch.atan2(r[..., 2, 1], r[..., 2, 2]),
            torch.asin((-r[..., 2, 0]).clamp(-1, 1)),
            torch.atan2(r[..., 1, 0], r[..., 0, 0]),
        ),
        dim=-1,
    )


def wind_to_body(alpha: Tensor, beta: Tensor) -> Tensor:
    """Wind axes: x along air-relative velocity, y right, z down."""
    ca, sa, cb, sb = alpha.cos(), alpha.sin(), beta.cos(), beta.sin()
    zero = torch.zeros_like(alpha)
    return torch.stack(
        (ca * cb, -ca * sb, -sa, sb, cb, zero, sa * cb, -sa * sb, ca), dim=-1
    ).reshape(*alpha.shape, 3, 3)


def structural_to_body(vector: Tensor) -> Tensor:
    """JSBSim structural aft/right/up -> FRD, with the SAME reference origin."""
    return torch.stack((-vector[..., 0], vector[..., 1], -vector[..., 2]), dim=-1)
