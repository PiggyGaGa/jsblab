# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted by jsblab from mjlab/utils/noise/noise_cfg.py.

"""Additive, identity-keyed observation noise."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jsbsim_torch.sim import CounterRandom


NoiseParam = float | tuple[float, ...]


@dataclass(frozen=True)
class ObservationNoise:
    stream: int
    uniform: bool
    offset: torch.Tensor
    scale: torch.Tensor

    def apply(
        self,
        data: torch.Tensor,
        random: CounterRandom,
        tick: torch.Tensor,
        episode: torch.Tensor,
    ) -> torch.Tensor:
        width = data.shape[1]
        for parameter in (self.offset, self.scale):
            if parameter.ndim == 1 and parameter.shape[0] != width:
                raise ValueError(f"Noise vector width must match the observation width {width}.")
        sample = random.uniform if self.uniform else random.normal
        draw = sample(tick, width, stream=self.stream, dtype=data.dtype, episode=episode)
        return data + (self.offset + self.scale * draw)


@dataclass(frozen=True, kw_only=True)
class _NoiseCfg:
    stream: int

    def _parameters(
        self, first: NoiseParam, second: NoiseParam, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if type(self.stream) is not int or not 0 <= self.stream < (1 << 32):
            raise ValueError("Observation noise requires a uint32 stream ID.")
        left = torch.tensor(first, device=device, dtype=dtype)
        right = torch.tensor(second, device=device, dtype=dtype)
        for value in (left, right):
            if value.ndim > 1 or value.numel() == 0 or not bool(torch.isfinite(value).all()):
                raise ValueError("Noise parameters must be finite scalars or nonempty vectors.")
        if left.ndim == right.ndim == 1 and left.shape != right.shape:
            raise ValueError("Vector noise parameters must have matching widths.")
        return left, right


@dataclass(frozen=True, kw_only=True)
class UniformNoiseCfg(_NoiseCfg):
    """Add uniform noise between the supplied low and high bounds."""

    low: NoiseParam = -1.0
    high: NoiseParam = 1.0

    def build(self, dtype: torch.dtype, device: torch.device) -> ObservationNoise:
        low, high = self._parameters(self.low, self.high, dtype, device)
        width = high - low
        if not bool(((width >= 0.0) & torch.isfinite(width)).all()):
            raise ValueError("Uniform noise requires an ordered, finite range.")
        return ObservationNoise(self.stream, True, low, width)


@dataclass(frozen=True, kw_only=True)
class GaussianNoiseCfg(_NoiseCfg):
    """Add Gaussian noise with the supplied mean and standard deviation."""

    mean: NoiseParam = 0.0
    std: NoiseParam = 1.0

    def build(self, dtype: torch.dtype, device: torch.device) -> ObservationNoise:
        mean, std = self._parameters(self.mean, self.std, dtype, device)
        if not bool((std >= 0.0).all()):
            raise ValueError("Gaussian noise standard deviation must be nonnegative.")
        return ObservationNoise(self.stream, False, mean, std)
