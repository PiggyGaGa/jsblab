"""Stateless per-identity Philox4x32-10 streams (BKE-020, SIM-006).

Uses public Torch integer operations, not private RNG operators or global seeds.
No hidden draw cursor: caller supplies an int64 sample counter (e.g. physics
ticks or reset count). Seed, stable identity and stream distinguish sequences.
"""

import math

import torch
from torch import Tensor

MASK32 = (1 << 32) - 1


def _mul32(multiplier, value):
    # 16-bit limbs keep every intermediate inside signed int64, including CUDA.
    a0, a1 = multiplier & 65535, multiplier >> 16
    b0, b1 = value & 65535, value >> 16
    p0, p1, p2 = a0 * b0, a0 * b1, a1 * b0
    carry = (p0 >> 16) + (p1 & 65535) + (p2 & 65535)
    lo = ((carry & 65535) << 16) | (p0 & 65535)
    hi = (a1 * b1 + (p1 >> 16) + (p2 >> 16) + (carry >> 16)) & MASK32
    return hi, lo


class CounterRandom:
    """Stable uint32 environment identities, explicit nonnegative int64 counters.

    Width does not change another call's sequence. Stream IDs are uint32 keys;
    use different IDs for unrelated processes. The optional uint32-range int64
    episode tensor distinguishes episodes. Replay requires the same episode and
    counter, in addition to seed/identity/stream.
    This layout is project-owned, not torch.rand sequence compatibility.
    """

    def __init__(self, seed: int, identities: Tensor):
        if type(seed) is not int or not 0 <= seed < (1 << 63):
            raise ValueError("Seed must be an integer in [0,2^63)")
        if (
            not isinstance(identities, Tensor)
            or identities.dtype != torch.long
            or identities.ndim != 1
            or identities.numel() < 1
        ):
            raise ValueError("Random identities require nonempty int64 [N]")
        if (
            not bool(((identities >= 0) & (identities <= MASK32)).all())
            or identities.unique().numel() != identities.numel()
        ):
            raise ValueError("Random identities must be unique uint32 values")
        self.seed = seed
        self._identities = identities.detach().clone()

    @property
    def identities(self):
        return self._identities.clone()

    def _words(self, counter, width, stream, episode):
        if (
            not isinstance(counter, Tensor)
            or counter.shape != self._identities.shape
            or counter.dtype != torch.long
            or counter.device != self._identities.device
        ):
            raise ValueError("Counter must be int64 [N] on the identity device")
        if type(width) is not int or width < 1 or width > MASK32:
            raise ValueError("Random width must be a positive uint32 integer")
        if type(stream) is not int or not 0 <= stream <= MASK32:
            raise ValueError("Stream ID must be uint32")
        blocks = (width + 3) // 4
        lane = torch.arange(blocks, device=counter.device, dtype=torch.long)[None, :]
        c0 = (counter[:, None] & MASK32).expand(-1, blocks)
        c1 = (counter[:, None] >> 32).expand(-1, blocks)
        c2 = lane.expand(counter.numel(), -1)
        c3 = self._identities[:, None].expand(-1, blocks)
        valid = counter >= 0
        k0, k1 = (self.seed & MASK32) ^ stream, self.seed >> 32
        if episode is not None:
            if (
                not isinstance(episode, Tensor)
                or episode.shape != counter.shape
                or episode.dtype != torch.long
                or episode.device != counter.device
            ):
                raise ValueError("Episode must be int64 [N] on the counter device")
            valid = valid & (episode >= 0) & (episode <= MASK32)
            k1 = k1 ^ (episode[:, None] & MASK32)
        # Fixed ten-round algorithm loop, never an environment loop.
        for _ in range(10):
            hi0, lo0 = _mul32(0xD2511F53, c0)
            hi1, lo1 = _mul32(0xCD9E8D57, c2)
            c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
            k0, k1 = (k0 + 0x9E3779B9) & MASK32, (k1 + 0xBB67AE85) & MASK32
        return torch.stack((c0, c1, c2, c3), -1).reshape(counter.numel(), -1)[
            :, :width
        ], valid

    def uniform(
        self,
        counter: Tensor,
        width: int,
        *,
        stream=0,
        dtype=torch.float32,
        episode=None,
    ):
        """[N,width] in (0,1), 32 random bits/value; invalid counters yield NaN."""
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("Random outputs require float32/float64")
        words, valid = self._words(counter, width, stream, episode)
        value = (words.to(dtype) + 0.5) / (1 << 32)
        value = value.clamp(torch.finfo(dtype).tiny, 1 - torch.finfo(dtype).eps / 2)
        return torch.where(valid[:, None], value, torch.nan)

    def normal(
        self,
        counter: Tensor,
        width: int,
        *,
        stream=0,
        dtype=torch.float32,
        episode=None,
    ):
        """Box-Muller transform; no global RNG or mutable process state."""
        if type(width) is not int or width < 1:
            raise ValueError("Normal width must be positive")
        pairs = (width + 1) // 2
        uniforms = self.uniform(
            counter, 2 * pairs, stream=stream, dtype=dtype, episode=episode
        )
        radius = torch.sqrt(-2 * torch.log(uniforms[:, 0::2]))
        angle = 2 * math.pi * uniforms[:, 1::2]
        return torch.stack((radius * angle.cos(), radius * angle.sin()), -1).reshape(
            counter.numel(), -1
        )[:, :width]

    def state_dict(self):
        return {
            "format": "counter-philox4x32-10/v1",
            "seed": self.seed,
            "identities": self.identities,
        }

    @classmethod
    def from_state_dict(cls, record):
        if (
            set(record) != {"format", "seed", "identities"}
            or record["format"] != "counter-philox4x32-10/v1"
        ):
            raise ValueError("Random stream record mismatch")
        return cls(record["seed"], record["identities"])
