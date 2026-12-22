"""Named continuous-state composition (BKE-013/016, SIM-004/005/011).

Continuous components read the SAME RK stage state. Sampled components read the
same pre-step state once when due; their explicit memory is then held during RK.
"""

import hashlib
import json
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType

import torch
from torch import Tensor

from ..dynamics.mass import MassProperties, MassPropertiesSample
from ..dynamics.state import FlightState, ModelOutput, Wrench
from ..profiling import physics_region

_HELD_CONTROLS: ContextVar[tuple[Tensor, dict] | None] = ContextVar(
    "jsbsim_torch_held_controls", default=None
)


@contextmanager
def held_control_scope(controls: Tensor):
    """Share pure command transforms only within one synchronous control step."""
    token = _HELD_CONTROLS.set((controls, {}))
    try:
        yield
    finally:
        _HELD_CONTROLS.reset(token)


def _field(name, width):
    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError(
            "Component names must be nonempty strings without edge whitespace"
        )
    if type(width) is not int or width < 0:
        raise ValueError("Continuous-state width must be a nonnegative integer")


@dataclass(frozen=True, init=False)
class StateLayout:
    """Immutable, ordered names/slices into FlightState.systems, not a second state."""

    specification: tuple
    size: int
    fingerprint: str
    _slices: Mapping = field(repr=False, compare=False, hash=False)

    def __init__(self, fields):
        entries = tuple(fields.items() if isinstance(fields, Mapping) else fields)
        slices, specification, offset = {}, [], 0
        for entry in entries:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError("State fields must be (name, width) pairs")
            name, width = entry
            _field(name, width)
            if name in slices:
                raise ValueError(f"Duplicate continuous-state name: {name}")
            slices[name] = slice(offset, offset + width)
            specification.append((name, width))
            offset += width
        specification = tuple(specification)
        digest = hashlib.sha256(
            json.dumps(specification, separators=(",", ":"), ensure_ascii=True).encode(
                "utf-8"
            )
        )
        object.__setattr__(self, "specification", specification)
        object.__setattr__(self, "size", offset)
        object.__setattr__(self, "fingerprint", digest.hexdigest())
        object.__setattr__(self, "_slices", MappingProxyType(slices))

    def state_slice(self, name: str) -> slice:
        try:
            return self._slices[name]
        except KeyError as error:
            raise KeyError(f"Unknown continuous-state name: {name}") from error

    def view(self, systems: Tensor, name: str) -> Tensor:
        """A view for initial-state setup or read-only stage evaluation."""
        if systems.ndim != 2 or systems.shape[1] != self.size:
            raise ValueError(f"System state must have shape [N,{self.size}]")
        return systems[:, self.state_slice(name)]

    def new_state(
        self, num_envs: int, *, device="cpu", dtype=torch.float32
    ) -> FlightState:
        return FlightState.zeros(
            num_envs, num_systems=self.size, device=device, dtype=dtype
        )


@dataclass(frozen=True)
class StageContext:
    """Read-only contract: tensors are views, never mutate them inside a component."""

    state: FlightState
    controls: Tensor
    time: Tensor
    layout: StateLayout
    component_name: str
    _mass_properties: MassProperties | MassPropertiesSample | None = None

    @property
    def local_state(self):
        return self.system(self.component_name)

    def system(self, name: str) -> Tensor:
        return self.layout.view(self.state.systems, name)

    def map_controls(self, transform: Callable, layout: StateLayout):
        """Evaluate a pure transform of held commands and their fixed layout.

        Results are read-only. A transform must not depend on time, state,
        mass or any sampled memory. Direct model calls have no shared scope.
        """
        scope = _HELD_CONTROLS.get()
        if scope is None or scope[0] is not self.controls:
            return transform(self.controls, layout)
        values = scope[1]
        key = (transform, layout)
        if key not in values:
            values[key] = transform(self.controls, layout)
        return values[key]

    @property
    def mass_properties(self) -> MassProperties | MassPropertiesSample:
        if self._mass_properties is None:
            raise ValueError(
                f"{self.component_name}: runtime mass parameters required; use Simulation or evaluate_with_mass_properties"
            )
        return self._mass_properties


@dataclass
class ComponentOutput:
    """Derivative for this component's declared slice, plus optional body wrench.

    None derivative is valid ONLY for a declared zero-width component. None
    wrench explicitly means that this component contributes no mechanical force.
    """

    derivative: Tensor | None = None
    wrench: Wrench | None = None


@dataclass(frozen=True)
class ContinuousComponent:
    name: str
    state_size: int
    evaluate: Callable[[StageContext], ComponentOutput]

    def __post_init__(self):
        _field(self.name, self.state_size)
        if not callable(self.evaluate):
            raise TypeError("Continuous component evaluate must be callable")


@dataclass(frozen=True)
class SampledContext(StageContext):
    ticks: Tensor | None = None
    interval: float = 0.0


@dataclass(frozen=True)
class SampledComponent:
    """Pure transition of explicit memory, sampled before a physical RK step."""

    name: str
    state_size: int
    period_steps: int
    evaluate: Callable[[SampledContext], Tensor]
    phase_steps: int = 0

    def __post_init__(self):
        _field(self.name, self.state_size)
        if (
            self.state_size == 0
            or type(self.period_steps) is not int
            or self.period_steps < 1
        ):
            raise ValueError("Sampled memory and period_steps must be positive")
        if (
            type(self.phase_steps) is not int
            or not 0 <= self.phase_steps < self.period_steps
        ):
            raise ValueError("Sample phase must be in [0,period_steps)")
        if not callable(self.evaluate):
            raise TypeError("Sampled transition must be callable")


class CompositeDynamics:
    """Adapt pure, named components to the existing Simulation DynamicsModel API.

    model_id identifies caller-owned model code AND parameters. Layout hashing
    additionally prevents restoring a snapshot with swapped same-sized slots.
    All component history must be in explicit slices; no callback side effects.
    """

    def __init__(self, components, *, model_id: str):
        self._components = tuple(components)
        if not all(
            isinstance(component, (ContinuousComponent, SampledComponent))
            for component in self.components
        ):
            raise TypeError(
                "CompositeDynamics requires continuous/sampled declarations"
            )
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("An explicit model code/parameter identifier is required")
        self._layout = StateLayout(
            (component.name, component.state_size) for component in self.components
        )
        schedule = [
            (c.name, c.period_steps, c.phase_steps)
            for c in self.components
            if isinstance(c, SampledComponent)
        ]
        schedule_id = hashlib.sha256(
            json.dumps(schedule, separators=(",", ":")).encode()
        ).hexdigest()
        self._has_sampled_components = bool(schedule)
        suffix = f"/schedule:{schedule_id}" if schedule else ""
        self._model_id = f"{model_id}/layout:{self.layout.fingerprint}{suffix}"

    @property
    def components(self):
        return self._components

    @property
    def layout(self):
        return self._layout

    @property
    def model_id(self):
        return self._model_id

    @property
    def has_sampled_components(self):
        return self._has_sampled_components

    @staticmethod
    def _tensor(value, shape, reference, label="Component tensor"):
        if (
            not isinstance(value, Tensor)
            or value.shape != shape
            or value.device != reference.device
            or value.dtype != reference.dtype
        ):
            raise ValueError(f"{label} must have shape {shape} on state device/dtype")

    def evaluate_with_mass_properties(
        self,
        state: FlightState,
        controls: Tensor,
        time: Tensor,
        properties: MassProperties | MassPropertiesSample,
    ) -> ModelOutput:
        return self(state, controls, time, mass_properties=properties)

    def sampled_update(self, state, controls, time, properties, ticks, physics_dt):
        """All updates see pre-update memory; no implicit order between components."""
        pieces = []
        for component in self.components:
            old = self.layout.view(state.systems, component.name)
            if isinstance(component, SampledComponent):
                context = SampledContext(
                    state,
                    controls,
                    time,
                    self.layout,
                    component.name,
                    properties,
                    ticks=ticks,
                    interval=physics_dt * component.period_steps,
                )
                with physics_region(f"Sampled / {component.name}"):
                    value = component.evaluate(context)
                self._tensor(
                    value, old.shape, state.data, f"{component.name}.sampled_state"
                )
                due = ticks.remainder(component.period_steps) == component.phase_steps
                pieces.append(torch.where(due[:, None], value, old))
            else:
                pieces.append(old)
        return torch.cat(pieces, -1) if pieces else state.systems.clone()

    def __call__(
        self,
        state: FlightState,
        controls: Tensor,
        time: Tensor,
        *,
        mass_properties: MassProperties | MassPropertiesSample | None = None,
    ) -> ModelOutput:
        n = state.data.shape[0]
        if state.systems.shape[1] != self.layout.size:
            raise ValueError(
                "FlightState continuous-state width does not match component layout"
            )
        if not isinstance(controls, Tensor) or controls.ndim != 2:
            raise ValueError("Composite controls require shape [N,A]")
        self._tensor(controls, (n, controls.shape[1]), state.data)
        self._tensor(time, (n,), state.data)
        if mass_properties is not None:
            if not isinstance(mass_properties, (MassProperties, MassPropertiesSample)):
                raise TypeError(
                    "mass_properties must be validated base properties or a stage sample"
                )
            self._tensor(mass_properties.mass, (n,), state.data)
            self._tensor(mass_properties.cg_body, (n, 3), state.data)
            self._tensor(mass_properties.inertia, (n, 3, 3), state.data)
        derivatives, forces, moments = [], [], []
        # Fixed topology/module loop, never a loop over batch environments.
        for component in self.components:
            context = StageContext(
                state, controls, time, self.layout, component.name, mass_properties
            )
            if isinstance(component, SampledComponent):
                derivatives.append(torch.zeros_like(context.local_state))
                continue
            with physics_region(f"Component / {component.name}"):
                result = component.evaluate(context)
            if not isinstance(result, ComponentOutput):
                raise TypeError(f"{component.name}: expected ComponentOutput")
            local_dot = result.derivative
            if local_dot is None:
                if component.state_size:
                    raise ValueError(
                        f"{component.name}: derivative missing for explicit system state"
                    )
                local_dot = state.data.new_empty((n, 0))
            self._tensor(
                local_dot,
                (n, component.state_size),
                state.data,
                f"{component.name}.derivative",
            )
            derivatives.append(local_dot)
            if result.wrench is not None:
                if not isinstance(result.wrench, Wrench):
                    raise TypeError(f"{component.name}: expected Wrench or None")
                self._tensor(
                    result.wrench.force_body,
                    (n, 3),
                    state.data,
                    f"{component.name}.force_body",
                )
                self._tensor(
                    result.wrench.moment_body,
                    (n, 3),
                    state.data,
                    f"{component.name}.moment_body",
                )
                forces.append(result.wrench.force_body)
                moments.append(result.wrench.moment_body)
        systems_dot = (
            torch.cat(derivatives, dim=-1)
            if derivatives
            else state.data.new_empty((n, 0))
        )
        if forces:
            wrench = Wrench(
                torch.stack(forces, dim=1).sum(1), torch.stack(moments, dim=1).sum(1)
            )
        else:
            wrench = Wrench.zeros_like(state)
        # Nonfinite values are deliberately preserved for Simulation's row fault latch.
        return ModelOutput(wrench, systems_dot)
