"""Opt-in, per-simulation timing for synchronous batched physics (PRF-001)."""

import math
import statistics
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps

import torch

from .compilation import current_compiler

_ACTIVE = ContextVar("jsbsim_torch_physics_step", default=None)
_DISABLED = nullcontext()


def physics_region(name: str):
    """Attribute a nested operation to a stable label inside a profiled step."""
    active = _ACTIVE.get()
    return _DISABLED if active is None else active.region(name)


def physics_phase(name: str, *, kernel: bool = False):
    """Keep timing outside optionally compiled, pure tensor operations."""

    def decorate(func):
        @wraps(func)
        def measured(*args, **kwargs):
            # A nested table or load belongs to its enclosing compiled graph.
            # No timing events or Python context lookups inside that graph.
            if torch.compiler.is_compiling():
                return func(*args, **kwargs)
            compiler = current_compiler() if kernel else None
            target = func if compiler is None else compiler.kernel(name, func)
            active = _ACTIVE.get()
            if active is None:
                return target(*args, **kwargs)
            with active.region(name if compiler is None else f"Compiled / {name}"):
                return target(*args, **kwargs)

        return measured

    return decorate


class _Step:
    """A boundary closes the previous interval and assigns it exactly once."""

    def __init__(self, device, record_functions):
        self.stream = (
            torch.cuda.current_stream(device) if device.type == "cuda" else None
        )
        self.record_functions = record_functions
        self.calls = Counter()
        self.intervals = []
        self.name = "Step overhead"
        self.calls[self.name] = 1
        self.start = self.stamp()

    def stamp(self):
        if self.stream is None:
            return time.perf_counter_ns()
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event

    def switch(self, name):
        self.intervals.append((self.name, self.stamp()))
        self.name = name

    @contextmanager
    def region(self, name):
        previous = self.name
        self.calls[name] += 1
        self.switch(name)
        try:
            if self.record_functions:
                with torch.profiler.record_function(f"physics::{name}"):
                    yield
            else:
                yield
        finally:
            self.switch(previous)

    def finish(self):
        self.switch(None)
        if self.stream is not None:
            # Resolve a single batch together. Never synchronize inside an RK stage.
            self.intervals[-1][1].synchronize()
        times = Counter()
        last = self.start
        for name, end in self.intervals:
            times[name] += (
                (end - last) / 1e6 if self.stream is None else last.elapsed_time(end)
            )
            last = end
        return times


class PhysicsProfiler:
    """Record a finite number of complete Simulation.step calls, excluding warmup.

    Attach a fresh instance to one simulation. Summaries are read on the stepping
    thread. CUDA uses the current stream's event timeline, CPU the host clock.
    Set record_functions=True for labels in an external torch.profiler trace.
    """

    def __init__(self, *, steps=60, warmup_steps=5, record_functions=False):
        if (
            type(steps) is not int
            or steps < 1
            or type(warmup_steps) is not int
            or warmup_steps < 0
        ):
            raise ValueError(
                "steps must be positive and warmup_steps nonnegative integers"
            )
        self.steps = steps
        self.warmup_steps = warmup_steps
        self.record_functions = record_functions
        self.warmed = 0
        self.stopped = False
        self._totals = Counter()
        self._calls = Counter()
        self._samples = []
        self._context = None

    @property
    def complete(self):
        return len(self._samples) >= self.steps

    @property
    def active(self):
        return not self.stopped and not self.complete

    def stop(self):
        """Keep the completed samples available for inspection after early stop."""
        self.stopped = True

    @property
    def measured_steps(self):
        return len(self._samples)

    @contextmanager
    def measure_step(self, simulation):
        if not self.active:
            yield
            return
        context = (
            str(simulation.device),
            str(simulation.dtype),
            simulation.num_envs,
            simulation.model_id,
            simulation.config.dt,
            simulation.config.decimation,
        )
        if self._context is not None and self._context != context:
            raise ValueError("Profile context changed. Create a new PhysicsProfiler.")
        self._context = context
        if self.warmed < self.warmup_steps:
            yield
            self.warmed += 1
            return
        step = _Step(simulation.device, self.record_functions)
        token = _ACTIVE.set(step)
        try:
            yield
        finally:
            _ACTIVE.reset(token)
        # Exceptions discard the whole step, including completed inner regions.
        times = step.finish()
        self._samples.append(sum(times.values()))
        self._totals.update(times)
        self._calls.update(step.calls)

    def summary(self):
        device, dtype, batch, model, dt, decimation = self._context or (None,) * 6
        n = self.measured_steps
        total = sum(self._samples)
        ordered = sorted(self._samples)
        return {
            "format": "jsbsim-torch/physics-profile/v1",
            "device": device,
            "dtype": dtype,
            "num_envs": batch,
            "model_id": model,
            "physics_dt_s": dt,
            "decimation": decimation,
            "clock": ("cuda_stream" if device.startswith("cuda") else "host")
            if device
            else None,
            "warmup_steps": self.warmup_steps,
            "warmed_steps": self.warmed,
            "requested_steps": self.steps,
            "measured_steps": n,
            "complete": self.complete,
            "stopped": self.stopped,
            "mean_ms": total / n if n else None,
            "median_ms": statistics.median(ordered) if n else None,
            "p95_ms": ordered[math.ceil(0.95 * n) - 1] if n else None,
            "phases": [
                {
                    "name": name,
                    "self_ms_per_step": ms / n,
                    "percent": 100 * ms / total if total else 0.0,
                    "calls_per_step": self._calls[name] / n,
                }
                for name, ms in self._totals.most_common()
            ],
        }
