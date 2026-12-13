"""Shared metadata checks and cold-path physical parameter ownership."""

import torch
from torch import Tensor


def tensor(value, shape, reference, label="Tensor"):
    if (
        not isinstance(value, Tensor)
        or value.shape != shape
        or value.device != reference.device
        or value.dtype != reference.dtype
    ):
        raise ValueError(f"{label} must have shape {shape} and match device/dtype")


def parameter(value, *, shape=None, reference=None, label="Parameter"):
    if not isinstance(value, Tensor) or value.dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise TypeError(f"{label} must be a float32/float64 tensor")
    if shape is not None and value.shape != shape:
        raise ValueError(f"{label} must have shape {shape}")
    if reference is not None and (
        value.device != reference.device or value.dtype != reference.dtype
    ):
        raise ValueError(f"{label} must match device/dtype")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{label} must be finite")
    return value.detach().clone()
