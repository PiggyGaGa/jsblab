"""Opt-in regional compilation for batched tensor physics (PRF-005)."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

import torch

PhysicsMode = Literal["auto", "eager", "compiled", "cuda-graph"]


def candidate_physics_modes(device: torch.device, mode: PhysicsMode):
    """Return the startup preference order for a fixed-topology simulation."""
    if mode == "auto":
        if device.type == "cuda":
            return ("cuda-graph", "compiled", "eager")
        return ("compiled", "eager")
    if mode not in ("eager", "compiled", "cuda-graph"):
        raise ValueError(f"Unknown physics mode: {mode!r}")
    return (mode,)


class PhysicsCompiler:
    """Own the compiled entry points of one fixed-topology simulation.

    TorchInductor specializes on tensor metadata and model configuration.
    Stage inputs, mass parameters and held controls remain runtime inputs.
    """

    def __init__(self):
        self._kernels = {}
        self._names = set()
        self.warmup_seconds = 0.0
        self.cuda_graph = False

    def kernel(self, name, function):
        if function not in self._kernels:
            self._kernels[function] = torch.compile(
                function, backend="inductor", fullgraph=True, dynamic=False
            )
            self._names.add(name)
        return self._kernels[function]

    def summary(self):
        return {
            "backend": "inductor",
            "torch_version": str(torch.__version__),
            "warmup_seconds": self.warmup_seconds,
            "cuda_graph": self.cuda_graph,
            "regions": sorted(self._names),
        }


_ACTIVE: ContextVar[PhysicsCompiler | None] = ContextVar(
    "jsbsim_torch_compiler", default=None
)


@contextmanager
def compiler_scope(compiler):
    token = _ACTIVE.set(compiler)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def current_compiler():
    return _ACTIVE.get()
