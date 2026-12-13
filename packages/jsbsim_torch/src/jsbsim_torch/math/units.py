"""Explicit SI boundaries (NUM-001); LBS denotes mass, LBS force uses LBF."""

import math

import torch

FT_TO_M = 0.3048
LB_TO_KG = 0.45359237
LBF_TO_N = 4.4482216152605
SLUG_TO_KG = LBF_TO_N / FT_TO_M
HP_TO_W = 550 * LBF_TO_N * FT_TO_M

# dimension, SI scale, SI offset; offsets apply only to absolute temperatures.
_UNITS = {
    "1": ("dimensionless", 1.0, 0.0),
    "M": ("length", 1.0, 0.0),
    "FT": ("length", FT_TO_M, 0.0),
    "IN": ("length", 0.0254, 0.0),
    "M2": ("area", 1.0, 0.0),
    "FT2": ("area", FT_TO_M**2, 0.0),
    "M3": ("volume", 1.0, 0.0),
    "IN3": ("volume", 0.0254**3, 0.0),
    "KG": ("mass", 1.0, 0.0),
    "LBS": ("mass", LB_TO_KG, 0.0),
    "SLUG": ("mass", SLUG_TO_KG, 0.0),
    "KG*M2": ("inertia", 1.0, 0.0),
    "SLUG*FT2": ("inertia", SLUG_TO_KG * FT_TO_M**2, 0.0),
    "N": ("force", 1.0, 0.0),
    "LBF": ("force", LBF_TO_N, 0.0),
    "N*M": ("moment", 1.0, 0.0),
    "LBF*FT": ("moment", LBF_TO_N * FT_TO_M, 0.0),
    "KG/M3": ("density", 1.0, 0.0),
    "SLUG/FT3": ("density", SLUG_TO_KG / FT_TO_M**3, 0.0),
    "M/S": ("speed", 1.0, 0.0),
    "FT/SEC": ("speed", FT_TO_M, 0.0),
    "KTS": ("speed", 1852.0 / 3600.0, 0.0),
    "RAD": ("angle", 1.0, 0.0),
    "DEG": ("angle", math.pi / 180.0, 0.0),
    "RAD/SEC": ("angular_speed", 1.0, 0.0),
    "RPM": ("angular_speed", math.pi / 30.0, 0.0),
    "PA": ("pressure", 1.0, 0.0),
    "PSF": ("pressure", LBF_TO_N / FT_TO_M**2, 0.0),
    "INHG": ("pressure", 3386.38, 0.0),
    "K": ("temperature", 1.0, 0.0),
    "R": ("temperature", 5.0 / 9.0, 0.0),
    "C": ("temperature", 1.0, 273.15),
    "W": ("power", 1.0, 0.0),
    "HP": ("power", HP_TO_W, 0.0),
    "KG/J": ("specific_fuel_consumption", 1.0, 0.0),
    "LBS/HP*HR": ("specific_fuel_consumption", LB_TO_KG / (HP_TO_W * 3600), 0.0),
    "S": ("time", 1.0, 0.0),
}


def convert(value: torch.Tensor | float, source: str, target: str):
    """Convert without moving tensors or changing dtype; reject dimension errors."""
    try:
        src, dst = _UNITS[source.upper()], _UNITS[target.upper()]
    except KeyError as exc:
        raise ValueError(f"Unsupported unit: {exc.args[0]}") from exc
    if src[0] != dst[0]:
        raise ValueError(f"Incompatible dimensions: {source} -> {target}")
    if isinstance(value, torch.Tensor) and not value.is_floating_point():
        raise TypeError("Physical quantities must use floating-point tensors")
    return (value * src[1] + src[2] - dst[2]) / dst[1]
