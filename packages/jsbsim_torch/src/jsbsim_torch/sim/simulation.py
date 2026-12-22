"""Batch-first RK4 runtime; pure stage callbacks, no native simulator dependency."""

import math
import time
from copy import copy, deepcopy
from dataclasses import dataclass
from functools import cached_property
from typing import Protocol

import torch
from torch import Tensor

from ..compilation import (
    PhysicsCompiler,
    PhysicsMode,
    candidate_physics_modes,
    compiler_scope,
)
from ..dynamics.atmosphere import StandardAtmosphere, air_data
from ..dynamics.mass import MassProperties, MassPropertiesSample
from ..dynamics.rigid_body import derivative, rigid_body_rates
from ..dynamics.state import FlightState, ModelOutput, Wrench
from ..math.rotation import normalize_quaternion, rotate, to_matrix
from ..profiling import PhysicsProfiler, physics_phase, physics_region
from .composition import held_control_scope

FAULT_STATE = 1
FAULT_MODEL = 2
FAULT_CONTROL = 4


class DynamicsModel(Protocol):
    def __call__(
        self, state: FlightState, controls: Tensor, time: Tensor
    ) -> ModelOutput:
        """Pure, row-independent stage evaluation. No mutation or random draws."""
        ...


class MassAwareDynamicsModel(Protocol):
    def evaluate_with_mass_properties(
        self,
        state: FlightState,
        controls: Tensor,
        time: Tensor,
        properties: MassProperties | MassPropertiesSample,
    ) -> ModelOutput:
        """Pure stage evaluation with read-only CURRENT runtime mass properties."""
        ...


@dataclass(frozen=True)
class SimulationConfig:
    dt: float = 1 / 60
    decimation: int = 1

    def __post_init__(self):
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Physics dt must be positive and finite")
        if type(self.decimation) is not int or self.decimation < 1:
            raise ValueError("Control decimation must be a positive integer")

    @property
    def control_dt(self):
        return self.dt * self.decimation

    @classmethod
    def from_periods(cls, physics_dt: float, control_dt: float):
        if not all(math.isfinite(t) and t > 0 for t in (physics_dt, control_dt)):
            raise ValueError("Physics/control periods must be positive and finite")
        ratio = control_dt / physics_dt
        decimation = round(ratio)
        if decimation < 1 or not math.isclose(
            ratio, decimation, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError("Control period must be an integer multiple of physics dt")
        return cls(physics_dt, decimation)


@dataclass
class StepResult:
    fault_codes: Tensor
    physics_steps: Tensor


def _valid_state(data):
    norm = torch.linalg.vector_norm(data[:, 6:10], dim=-1)
    return (
        torch.isfinite(data).all(-1)
        & torch.isfinite(norm)
        & (norm > torch.finfo(data.dtype).eps)
    )


@physics_phase("Model validation and dynamics", kernel=True)
def _validated_rates(
    velocity, omega, quaternion, rotation, properties, output, gravity
):
    """Quarantine non-finite loads and evaluate all independent rows together."""
    model_valid = (
        torch.isfinite(output.wrench.force_body).all(-1)
        & torch.isfinite(output.wrench.moment_body).all(-1)
        & torch.isfinite(output.systems_dot).all(-1)
    )
    safe = ModelOutput(
        Wrench(
            torch.where(model_valid[:, None], output.wrench.force_body, 0.0),
            torch.where(model_valid[:, None], output.wrench.moment_body, 0.0),
        ),
        torch.where(model_valid[:, None], output.systems_dot, 0.0),
    )
    return rigid_body_rates(
        velocity, omega, quaternion, rotation, properties, safe, gravity
    ), ~model_valid


def _initial_data(state: FlightState):
    if not bool(_valid_state(state.data).all()):
        raise ValueError(
            "Initial/reset state must be finite with a nondegenerate quaternion"
        )
    data = state.data.detach().clone()
    data[:, 6:10] = normalize_quaternion(data[:, 6:10])
    return data


# Keep Python memoization outside the tensor graph. All models, including
# zero-wrench and custom airframes, use this transform in the derivative.
_stage_rotation = physics_phase("Stage rotation", kernel=True)(to_matrix)


class _StageState(FlightState):
    """Read-only RK input. The next stage gets a new instance and rotation."""

    @cached_property
    def body_to_ned(self) -> Tensor:
        return _stage_rotation(self.quaternion)


def _copy_step_inputs(source, target):
    """Refresh scratch buffers in place, including resettable mass parameters."""
    for a, b in (
        (source._state.data, target._state.data),
        (source._ticks, target._ticks),
        (source._faults, target._faults),
        (source._gravity, target._gravity),
        (source._properties.mass, target._properties.mass),
        (source._properties.cg_body, target._properties.cg_body),
        (source._properties.inertia, target._properties.inertia),
    ):
        b.copy_(a)


class _CudaStep:
    """Capture one complete control step over owned, fixed-address buffers."""

    def __init__(self, source, scratch, controls):
        self.scratch = scratch
        with torch.inference_mode(False):
            self.controls = controls.detach().clone().contiguous()
        with torch.cuda.device(source.device):
            current = torch.cuda.current_stream(source.device)
            stream = torch.cuda.Stream(device=source.device)
            stream.wait_stream(current)
            try:
                # Warm the exact shapes, strides and callbacks before capture.
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        _copy_step_inputs(source, scratch)
                        scratch._advance(self.controls)
                    _copy_step_inputs(source, scratch)
                current.wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                # Restore the caller's stream even if capture_begin/end fails.
                with (
                    torch.cuda.stream(stream),
                    torch.cuda.graph(self.graph, stream=stream),
                ):
                    self.result = scratch._advance(self.controls)
            finally:
                # Finish any warmup work before temporary buffers can be
                # released and a different automatic candidate is attempted.
                current.wait_stream(stream)

    def replay(self, simulation, controls):
        if (
            controls.shape != self.controls.shape
            or simulation.config != self.scratch.config
        ):
            raise ValueError(
                "CUDA graph control shape or integration settings changed; compile again."
            )
        with torch.cuda.device(simulation.device):
            _copy_step_inputs(simulation, self.scratch)
            self.controls.copy_(controls)
            self.graph.replay()
            simulation._state.data.copy_(self.scratch._state.data)
            simulation._ticks.copy_(self.result.physics_steps)
            simulation._faults.copy_(self.result.fault_codes)
            return StepResult(simulation._faults.clone(), simulation._ticks.clone())


class Simulation:
    """Fixed-topology CPU/CUDA simulation with per-row parameters and fault latches.

    Integration is RK4 with force and system derivatives re-evaluated at all
    four stages; controls are held across decimation. Quaternion projection is
    applied only at the end of each physical step. No autograd graph is retained.
    Faulted rows freeze at their last finite committed state until explicit reset.
    """

    def __init__(
        self,
        initial_state: FlightState,
        properties: MassProperties,
        *,
        model: DynamicsModel | MassAwareDynamicsModel | None = None,
        model_id: str | None = None,
        config: SimulationConfig | None = None,
        gravity_ned: Tensor | None = None,
    ):
        self.config = config or SimulationConfig()
        self.profiler: PhysicsProfiler | None = None
        self._compiler: PhysicsCompiler | None = None
        self._cuda_step: _CudaStep | None = None
        self._physics_execution: dict | None = None
        self._state = FlightState(_initial_data(initial_state))
        self._initial = self._state.data.clone()
        self.num_envs = self._state.data.shape[0]
        self.device, self.dtype = self._state.data.device, self._state.data.dtype
        self._properties = self._copy_properties(properties)
        self._model = model
        for name in ("sample_mass", "prepare_step", "finalize_step", "validate_state"):
            hook = getattr(model, name, None)
            if hook is not None and not callable(hook):
                raise TypeError(f"{name} must be callable")
            setattr(self, "_" + name, hook)
        self._sampled_update = getattr(model, "sampled_update", None)
        if getattr(model, "has_sampled_components", True) is False:
            self._sampled_update = None
        if self._sampled_update is not None and not callable(self._sampled_update):
            raise TypeError("sampled_update must be callable")
        self._mass_evaluator = getattr(model, "evaluate_with_mass_properties", None)
        if self._mass_evaluator is not None and not callable(self._mass_evaluator):
            raise TypeError("evaluate_with_mass_properties must be callable")
        if model is not None and (
            not isinstance(model_id, str) or not model_id.strip()
        ):
            raise ValueError(
                "A custom model requires an explicit nonempty model_id for snapshot provenance"
            )
        self.model_id = model_id if model is not None else "zero-wrench/v1"
        self._validate_domain(self._state.data, self._properties)
        if gravity_ned is None:
            gravity_ned = torch.zeros(
                (self.num_envs, 3), device=self.device, dtype=self.dtype
            )
            gravity_ned[:, 2] = 9.80665
        self._check_tensor(gravity_ned, (self.num_envs, 3))
        if not bool(torch.isfinite(gravity_ned).all()):
            raise ValueError("Gravity must be finite")
        self._gravity = gravity_ned.detach().clone()
        self._ticks = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._faults = torch.zeros_like(self._ticks)
        self._atmosphere = StandardAtmosphere(device=self.device, dtype=self.dtype)

    def _check_tensor(self, tensor, shape, dtype=None):
        if (
            not isinstance(tensor, Tensor)
            or tensor.shape != shape
            or tensor.device != self.device
            or tensor.dtype != (self.dtype if dtype is None else dtype)
        ):
            raise ValueError(
                f"Expected tensor {shape}, device={self.device}, dtype={dtype or self.dtype}"
            )

    def _copy_properties(self, properties):
        self._check_tensor(properties.mass, (self.num_envs,))
        return MassProperties(properties.mass, properties.cg_body, properties.inertia)

    def _validate_domain(self, data, properties):
        """Cold transactional model-domain checks for construction/reset/load."""
        if self._validate_state is not None:
            valid = self._validate_state(FlightState(data), properties)
            self._check_tensor(valid, (self.num_envs,), torch.bool)
            if not bool(valid.all()):
                raise ValueError("State is outside the model's fuel/mass domain")

    @physics_phase("Mass properties")
    def _stage_mass(self, state):
        if self._sample_mass is None:
            return self._properties, torch.zeros(
                self.num_envs, device=self.device, dtype=torch.bool
            )
        sample = self._sample_mass(state, self._properties)
        if not isinstance(sample, MassPropertiesSample):
            raise TypeError("sample_mass must return MassPropertiesSample")
        for value, shape in (
            (sample.mass, (self.num_envs,)),
            (sample.cg_body, (self.num_envs, 3)),
            (sample.inertia, (self.num_envs, 3, 3)),
            (sample.cg_dot, (self.num_envs, 3)),
            (sample.mass_dot, (self.num_envs,)),
            (sample.inertia_dot, (self.num_envs, 3, 3)),
        ):
            self._check_tensor(value, shape)
        self._check_tensor(sample.valid, (self.num_envs,), torch.bool)
        return sample.safe(self._properties), ~sample.valid

    @property
    def time(self):
        return self._ticks.to(self.dtype) * self.config.dt

    @property
    def fault_codes(self):
        return self._faults.clone()

    @property
    def physics_steps(self):
        return self._ticks.clone()

    def read_state(self, env_ids=None) -> FlightState:
        """Owned snapshot, optionally selecting rows before copying (VIS-003).

        Later stepping/resetting cannot overwrite the caller's data. Selection
        uses the same validated ordering as the public reset/parameter APIs.
        """
        if env_ids is None:
            return self._state.clone()
        ids = self.env_indices(env_ids)
        if ids.numel() == 0:
            raise ValueError("A state selection must contain at least one row")
        return FlightState(self._state.data[ids])

    def read_initial_state(self, env_ids=None) -> FlightState:
        """Owned constructor-state rows, in index order, for preparing a reset."""
        if env_ids is None:
            return FlightState(self._initial.clone())
        ids = self.env_indices(env_ids)
        if ids.numel() == 0:
            raise ValueError("An initial state selection must contain at least one row")
        return FlightState(self._initial[ids])

    def mass_properties(self) -> MassProperties:
        """Current gross properties; cold owned copy with domain validation."""
        properties, invalid = self._stage_mass(self._state)
        if bool(invalid.any()):
            raise ValueError("Current dynamic mass sample is invalid")
        return self._copy_properties(properties)

    def base_mass_properties(self) -> MassProperties:
        """Owned base properties; dry carrier for fuel models, total otherwise."""
        return self._copy_properties(self._properties)

    def read_mass_sample(self) -> MassPropertiesSample:
        """Owned gross properties/rates, with NaN diagnostics for invalid rows."""
        properties, invalid = self._stage_mass(self._state)
        if not isinstance(properties, MassPropertiesSample):
            return MassPropertiesSample(
                properties.mass.clone(),
                properties.cg_body.clone(),
                properties.inertia.clone(),
                torch.zeros_like(properties.cg_body),
                torch.zeros_like(properties.mass),
                torch.zeros_like(properties.inertia),
                ~invalid,
            )
        values = (
            properties.mass,
            properties.cg_body,
            properties.inertia,
            properties.cg_dot,
            properties.mass_dot,
            properties.inertia_dot,
        )
        return MassPropertiesSample(
            *(
                torch.where(
                    (~invalid).reshape(self.num_envs, *([1] * (v.ndim - 1))),
                    v,
                    torch.nan,
                )
                for v in values
            ),
            (~invalid).clone(),
        )

    @physics_phase("State preparation")
    def _prepare_stage(self, state, controls, time, ticks, flags):
        """Prepare held fuel flow and sampled memory once per physics tick."""
        original = state.data
        dt = self.config.dt
        data = original
        if self._prepare_step is not None:
            candidate = self._prepare_step(state, controls, time, self._properties, dt)
            self._check_tensor(candidate, original.shape)
            valid_prepare = _valid_state(candidate)
            flags = flags | (~valid_prepare).to(torch.long) * FAULT_MODEL
            data = torch.where(valid_prepare[:, None], candidate, original)
        if self._sampled_update is not None:
            prepared = FlightState(data)
            properties, invalid_mass = self._stage_mass(prepared)
            flags = flags | invalid_mass.to(torch.long) * FAULT_MODEL
            systems = self._sampled_update(
                prepared, controls, time, properties, ticks, dt
            )
            self._check_tensor(systems, self._state.systems.shape)
            valid_sample = torch.isfinite(systems).all(-1)
            flags = flags | (~valid_sample).to(torch.long) * FAULT_MODEL
            data = data.clone()
            data[:, 13:] = torch.where(valid_sample[:, None], systems, data[:, 13:])
        return data, flags

    @physics_phase("Model evaluation")
    def _evaluate_model(self, state, controls, time, properties):
        if self._mass_evaluator is not None:
            output = self._mass_evaluator(state, controls, time, properties)
        elif self._model is not None:
            output = self._model(state, controls, time)
        else:
            output = ModelOutput(
                Wrench.zeros_like(state), torch.zeros_like(state.systems)
            )
        self._check_tensor(output.wrench.force_body, (self.num_envs, 3))
        self._check_tensor(output.wrench.moment_body, (self.num_envs, 3))
        self._check_tensor(output.systems_dot, state.systems.shape)
        return output

    @torch.no_grad()
    def initial_rates(
        self, state: FlightState, controls: Tensor
    ) -> tuple[FlightState, Tensor]:
        """Evaluate a reset candidate at tick zero without advancing the simulation.

        Return prepared memory and the instantaneous SI state derivative. Invalid
        rows have NaN rates so a trim search can reject them independently.
        """
        self._check_tensor(state.data, self._state.data.shape)
        if controls.ndim != 2:
            raise ValueError("Controls must have shape [N,A]")
        self._check_tensor(controls, (self.num_envs, controls.shape[1]))
        time = state.data.new_zeros(self.num_envs)
        valid = _valid_state(state.data) & torch.isfinite(controls).all(-1)
        if self._validate_state is not None:
            valid &= self._validate_state(state, self._properties)
        candidate = FlightState(torch.where(valid[:, None], state.data, self._initial))
        candidate.quaternion.copy_(normalize_quaternion(candidate.quaternion))
        controls = torch.where(valid[:, None], controls, 0.0)
        ticks = torch.zeros_like(self._ticks)
        flags = torch.zeros_like(ticks)
        data, flags = self._prepare_stage(candidate, controls, time, ticks, flags)
        prepared = FlightState(data)
        properties, invalid = self._stage_mass(prepared)
        output = self._evaluate_model(prepared, controls, time, properties)
        rates = derivative(prepared, properties, output, self._gravity)
        valid &= (flags == 0) & ~invalid & torch.isfinite(rates).all(-1)
        return prepared, torch.where(valid[:, None], rates, torch.nan)

    def _checked_controls(self, controls):
        if controls is None:
            controls = self._state.data.new_empty((self.num_envs, 0))
        if not isinstance(controls, Tensor) or controls.ndim != 2:
            raise ValueError("Controls must have shape [N,A]")
        self._check_tensor(controls, (self.num_envs, controls.shape[1]))
        return controls

    def _physics_scratch(self, compiler, *, control_step=False):
        """Copy runtime state while sharing the read-only model topology."""
        scratch = copy(self)
        if not control_step:
            scratch.config = SimulationConfig(dt=self.config.dt, decimation=1)
        with torch.inference_mode(False):
            scratch._state = self._state.clone()
            scratch._faults = self._faults.clone()
            scratch._ticks = self._ticks.clone()
            scratch._gravity = self._gravity.clone()
            scratch._properties = self._copy_properties(self._properties)
        scratch.profiler = None
        scratch._compiler = compiler
        scratch._cuda_step = None
        scratch._physics_execution = None
        return scratch

    @torch.no_grad()
    def compile_physics(
        self, controls: Tensor | None = None, *, cuda_graph=False
    ) -> dict:
        """Warm up selected tensor regions on isolated state.

        Call before stepping with representative controls. The scratch
        simulation owns all mutable integration state. Publish the compiler
        and optional CUDA graph only after success.
        """
        if cuda_graph and self.device.type != "cuda":
            raise ValueError("CUDA graph execution requires a CUDA simulation.")
        controls = self._checked_controls(controls)
        compiler = PhysicsCompiler()
        scratch = self._physics_scratch(compiler, control_step=cuda_graph)
        start = time.perf_counter()
        if cuda_graph:
            graph = _CudaStep(self, scratch, controls)
        else:
            scratch.step(controls)
            graph = None
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        compiler.warmup_seconds = time.perf_counter() - start
        compiler.cuda_graph = cuda_graph
        self._compiler = compiler
        self._cuda_step = graph
        self._physics_execution = None
        return compiler.summary()

    @torch.no_grad()
    def configure_physics(
        self, controls: Tensor | None = None, *, mode: PhysicsMode = "auto"
    ) -> dict:
        """Select a mode once at startup, with isolated automatic fallback.

        An error in the eager probe propagates to the caller. Explicit modes
        propagate preparation errors. Live integration errors are never retried.
        """
        controls = self._checked_controls(controls)
        candidates = candidate_physics_modes(self.device, mode)
        failures = []
        started = time.perf_counter()
        selected = "eager"
        for candidate in candidates:
            if candidate == "eager":
                if failures:
                    # Ensure a compiler failure has not hidden an incompatible
                    # model or an unusable device. Preserve current state/mode
                    # if even the eager scratch step fails.
                    self._physics_scratch(None).step(controls)
                    if self.device.type == "cuda":
                        torch.cuda.current_stream(self.device).synchronize()
                self.use_eager_physics()
                selected = candidate
                break
            try:
                self.compile_physics(controls, cuda_graph=candidate == "cuda-graph")
            except Exception as exc:
                if mode != "auto":
                    raise
                message = str(exc).strip()
                failures.append(
                    {
                        "mode": candidate,
                        "reason": f"{type(exc).__name__}: {message[:1000]}",
                    }
                )
            else:
                selected = candidate
                break
        self._physics_execution = {
            "requested_mode": mode,
            "effective_mode": selected,
            "warmup_seconds": time.perf_counter() - started,
            "fallbacks": failures,
        }
        return deepcopy(self._physics_execution)

    def use_eager_physics(self):
        """Release this simulation's compiled dispatch without changing state."""
        self._compiler = None
        self._cuda_step = None
        self._physics_execution = None

    @property
    def physics_mode(self):
        if self._cuda_step is not None:
            return "cuda-graph"
        return "compiled" if self._compiler is not None else "eager"

    @property
    def physics_execution(self) -> dict | None:
        return deepcopy(self._physics_execution)

    @property
    def physics_compilation(self) -> dict | None:
        return self._compiler.summary() if self._compiler is not None else None

    @torch.no_grad()
    def step(self, controls: Tensor | None = None) -> StepResult:
        if self.profiler is not None and self.profiler.active:
            with self.profiler.measure_step(self):
                return self._advance(controls)
        return self._advance(controls)

    def _advance(self, controls: Tensor | None) -> StepResult:
        controls = self._checked_controls(controls)
        if self._cuda_step is not None:
            with physics_region("CUDA graph replay"):
                return self._cuda_step.replay(self, controls)
        bad_control = ~torch.isfinite(controls).all(-1)
        controls = torch.where(bad_control[:, None], 0.0, controls)
        with held_control_scope(controls), compiler_scope(self._compiler):
            return self._integrate(controls, bad_control)

    def _integrate(self, controls: Tensor, bad_control: Tensor) -> StepResult:
        dt = self.config.dt
        for _ in range(self.config.decimation):
            flags = bad_control.to(torch.long) * FAULT_CONTROL

            def stage(data, time):
                nonlocal flags
                with physics_region("State validation"):
                    valid = _valid_state(data)
                    flags = flags | (~valid).to(torch.long) * FAULT_STATE
                    # Quarantining numerical stage inputs also protects model lookups.
                    state = _StageState(
                        torch.where(valid[:, None], data, self._state.data)
                    )
                properties, invalid_mass = self._stage_mass(state)
                flags = flags | invalid_mass.to(torch.long) * FAULT_MODEL
                output = self._evaluate_model(state, controls, time, properties)
                rates, invalid_model = _validated_rates(
                    state.velocity_body,
                    state.omega_body,
                    state.quaternion,
                    state.body_to_ned,
                    properties,
                    output,
                    self._gravity,
                )
                flags = flags | invalid_model.to(torch.long) * FAULT_MODEL
                return rates

            original, time = self._state.data, self.time
            data, flags = self._prepare_stage(
                self._state, controls, time, self._ticks, flags
            )
            with physics_region("RK4 integration"):
                k1 = stage(data, time)
                k2 = stage(data + 0.5 * dt * k1, time + 0.5 * dt)
                k3 = stage(data + 0.5 * dt * k2, time + 0.5 * dt)
                k4 = stage(data + dt * k3, time + dt)
                candidate = data + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
                candidate[:, 6:10] = normalize_quaternion(candidate[:, 6:10])
            if self._finalize_step is not None:
                candidate = self._finalize_step(candidate, self._properties)
                self._check_tensor(candidate, original.shape)
                _, invalid_mass = self._stage_mass(FlightState(candidate))
                flags = flags | invalid_mass.to(torch.long) * FAULT_MODEL
            with physics_region("State commit"):
                valid = _valid_state(candidate)
                flags = flags | (~valid).to(torch.long) * FAULT_STATE
                accepted = (flags == 0) & (self._faults == 0)
                self._state.data.copy_(
                    torch.where(accepted[:, None], candidate, original)
                )
                self._ticks.add_(accepted.to(torch.long))
                self._faults.bitwise_or_(flags)
        return StepResult(self._faults.clone(), self._ticks.clone())

    def _indices(self, env_ids):
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        if not isinstance(env_ids, Tensor):
            env_ids = torch.as_tensor(env_ids, device=self.device)
        if env_ids.device != self.device or env_ids.ndim != 1:
            raise ValueError("env_ids must be a 1D index/mask on the simulation device")
        if env_ids.numel() == 0:
            return env_ids.to(dtype=torch.long)
        if env_ids.dtype == torch.bool:
            if env_ids.shape != (self.num_envs,):
                raise ValueError("Reset mask must have shape [N]")
            env_ids = env_ids.nonzero(as_tuple=False).flatten()
        elif env_ids.dtype != torch.long:
            raise TypeError("env_ids must be int64 indices or a bool mask")
        if not bool(((env_ids >= 0) & (env_ids < self.num_envs)).all()):
            raise IndexError("env_ids outside the batch")
        if env_ids.unique().numel() != env_ids.numel():
            raise ValueError("env_ids must not contain duplicates")
        return env_ids

    def env_indices(self, env_ids=None):
        """Cold-path validated indices for public batch parameter/reset APIs."""
        return self._indices(env_ids).clone()

    @torch.no_grad()
    def reset(self, env_ids=None, *, state: FlightState | None = None):
        """Reset selected body/system memory, clocks and fault latches, atomically.

        `state` uses [M,13+S] in index order. None restores constructor state.
        Mass/gravity parameters are retained. Reset validation is a cold path.
        """
        ids = self._indices(env_ids)
        if state is None:
            data = self._initial[ids]
        else:
            self._check_tensor(state.data, (ids.numel(), self._state.data.shape[1]))
            data = _initial_data(state)
        candidate = self._state.data.clone()
        candidate[ids] = data
        self._validate_domain(candidate, self._properties)
        self._state.data[ids] = data
        self._ticks[ids], self._faults[ids] = 0, 0

    @torch.no_grad()
    def configure_mass(self, properties: MassProperties, env_ids=None):
        """Set base [M] parameters at a reset boundary (dry mass for fuel models)."""
        ids = self._indices(env_ids)
        self._check_tensor(properties.mass, (ids.numel(),))
        checked = MassProperties(
            properties.mass, properties.cg_body, properties.inertia
        )
        if not bool(((self._ticks[ids] == 0) & (self._faults[ids] == 0)).all()):
            raise ValueError("Base mass parameter changes require reset first")
        candidate = self._copy_properties(self._properties)
        candidate.mass[ids], candidate.cg_body[ids], candidate.inertia[ids] = (
            checked.mass,
            checked.cg_body,
            checked.inertia,
        )
        self._validate_domain(self._state.data, candidate)
        self._properties.mass[ids] = checked.mass
        self._properties.cg_body[ids] = checked.cg_body
        self._properties.inertia[ids] = checked.inertia

    @torch.no_grad()
    def refresh(
        self, *, wind_ned: Tensor | None = None, origin_altitude_m: float = 0.0
    ):
        """Pure derived readings, no clock/RNG/history updates; returns owned tensors."""
        if not math.isfinite(origin_altitude_m):
            raise ValueError("Origin altitude must be finite")
        if wind_ned is None:
            wind_ned = torch.zeros_like(self._state.position_ned)
        self._check_tensor(wind_ned, (self.num_envs, 3))
        state = self._state
        atmosphere = self._atmosphere(origin_altitude_m - state.position_ned[:, 2])
        air = air_data(
            state.velocity_body, state.quaternion, wind_ned, atmosphere.density
        )
        properties, invalid_mass = self._stage_mass(state)
        cg_dot = (
            properties.cg_dot
            if isinstance(properties, MassPropertiesSample)
            else torch.zeros_like(state.position_ned)
        )
        cg_dot = torch.where(invalid_mass[:, None], torch.nan, cg_dot)
        return {
            "velocity_ned": rotate(state.quaternion, state.velocity_body),
            "cg_position_velocity_ned": rotate(
                state.quaternion, state.velocity_body + cg_dot
            ),
            "cg_dot_body": cg_dot,
            "air_velocity_body": air.velocity_body,
            "airspeed": air.speed,
            "alpha": air.alpha,
            "beta": air.beta,
            "dynamic_pressure": air.dynamic_pressure,
            "low_speed": air.low_speed,
            "temperature": atmosphere.temperature,
            "pressure": atmosphere.pressure,
            "density": atmosphere.density,
            "atmosphere_valid": atmosphere.valid,
        }

    def state_dict(self):
        """Tensor-only state plus metadata; custom model code/config is caller-owned.

        model_id MUST identify the model configuration, including constant tensors.
        Same device/version/model is the replay contract; RNG is absent by design.
        """
        return {
            "format_version": 1,
            "model_id": self.model_id,
            "dt": self.config.dt,
            "decimation": self.config.decimation,
            "state": self._state.data.clone(),
            "initial": self._initial.clone(),
            "mass": self._properties.mass.clone(),
            "cg": self._properties.cg_body.clone(),
            "inertia": self._properties.inertia.clone(),
            "gravity": self._gravity.clone(),
            "physics_steps": self._ticks.clone(),
            "fault_codes": self._faults.clone(),
        }

    @torch.no_grad()
    def load_state_dict(self, snapshot):
        """Validate the entire snapshot before mutating; no implicit dtype/device cast."""
        expected = {
            "format_version",
            "model_id",
            "dt",
            "decimation",
            "state",
            "initial",
            "mass",
            "cg",
            "inertia",
            "gravity",
            "physics_steps",
            "fault_codes",
        }
        if set(snapshot) != expected:
            raise ValueError("Snapshot fields do not match format v1")
        if (
            snapshot["format_version"] != 1
            or snapshot["model_id"] != self.model_id
            or snapshot["dt"] != self.config.dt
            or snapshot["decimation"] != self.config.decimation
        ):
            raise ValueError("Snapshot model/integration configuration mismatch")
        for name in ("state", "initial"):
            self._check_tensor(snapshot[name], self._state.data.shape)
            if not bool(_valid_state(snapshot[name]).all()):
                raise ValueError(
                    "Snapshot state is nonfinite or quaternion is degenerate"
                )
            norms = torch.linalg.vector_norm(snapshot[name][:, 6:10], dim=-1)
            tolerance = 64 * torch.finfo(self.dtype).eps
            if not torch.allclose(
                norms, torch.ones_like(norms), atol=tolerance, rtol=tolerance
            ):
                raise ValueError("Snapshot quaternions must already be normalized")
        for name in ("physics_steps", "fault_codes"):
            self._check_tensor(snapshot[name], (self.num_envs,), torch.long)
            if not bool((snapshot[name] >= 0).all()):
                raise ValueError("Snapshot clocks/fault codes cannot be negative")
        if not bool((snapshot["fault_codes"] <= 7).all()):
            raise ValueError("Snapshot contains unknown fault bits")
        self._check_tensor(snapshot["gravity"], (self.num_envs, 3))
        if not bool(torch.isfinite(snapshot["gravity"]).all()):
            raise ValueError("Snapshot gravity must be finite")
        checked = self._copy_properties(
            MassProperties(snapshot["mass"], snapshot["cg"], snapshot["inertia"])
        )
        self._validate_domain(snapshot["state"], checked)
        self._validate_domain(snapshot["initial"], checked)
        self._state.data.copy_(snapshot["state"])
        self._initial.copy_(snapshot["initial"])
        self._gravity.copy_(snapshot["gravity"])
        self._ticks.copy_(snapshot["physics_steps"])
        self._faults.copy_(snapshot["fault_codes"])
        self._properties = checked
