"""Declarative generic component assembly, not a full JSBSim XML loader.

Schema and lifecycle: requirements/17-generic-runtime-and-models.md (BKE-025).
Optional fuel and dry/gross semantics: requirements/21-fuel-and-variable-mass.md.
All static matrices/geometry are constructed once. Runtime histories remain in
FlightState; writable named parameters have a separate transactional checkpoint.
"""

import hashlib
import json
from dataclasses import dataclass

import torch

from ..dynamics.aerodynamics import coefficient_wrench
from ..dynamics.auxiliary import FlightEnvironment, point_air_velocity
from ..dynamics.contact import PointContact
from ..dynamics.controls import FirstOrderActuatorBank, first_order_derivative
from ..dynamics.effectors import ThrustArray
from ..dynamics.fuel import FuelTankBank
from ..dynamics.mass import MassProperties
from ..dynamics.propeller import Propeller
from ..dynamics.shaft import DynamicPropeller, TorqueSpeedDrive, carrier_mass_properties
from ..dynamics.systems import DelayLine, LinearStateSpace, PIDController
from ..dynamics.terrain import PlaneSurface
from ..dynamics.wind import CosineGust, GaussianGust, WindField
from ..math.rotation import apply_matrix
from ..math.tables import Table1D
from ..sim.composition import (
    ComponentOutput,
    CompositeDynamics,
    ContinuousComponent,
    SampledComponent,
    StateLayout,
)
from ..sim.fuel import FuelMassDynamics
from ..sim.parameters import BatchedParameters
from ..sim.random import CounterRandom
from ..sim.simulation import Simulation, SimulationConfig
from .expressions import FunctionGraph
from .initialization import InitialStateRecord, read_json
from .trim import TrimResult


def _fields(record, allowed, required=()):
    if (
        not isinstance(record, dict)
        or set(record) - set(allowed)
        or set(required) - set(record)
    ):
        raise ValueError(
            f"Configuration fields mismatch; allowed={sorted(allowed)}, required={sorted(required)}"
        )


@dataclass
class ConfiguredSimulation:
    simulation: Simulation
    model: CompositeDynamics
    controls: StateLayout
    environment: FlightEnvironment
    parameters: BatchedParameters | None
    random: CounterRandom
    wind_states: tuple
    _episodes: torch.Tensor
    trim_result: TrimResult | None = None

    @property
    def episodes(self):
        return self._episodes.clone()

    def step(self, controls=None):
        if controls is None and self.trim_result is not None:
            controls = self.trim_result.controls
        if controls is None:
            controls = torch.zeros(
                (self.simulation.num_envs, self.controls.size),
                device=self.simulation.device,
                dtype=self.simulation.dtype,
            )
        if controls.ndim != 2 or controls.shape[1] != self.controls.size:
            raise ValueError("Controls do not match declared named layout")
        return self.simulation.step(controls)

    def reset(self, env_ids=None, *, state=None, advance_random=True):
        ids = self.simulation.env_indices(env_ids)
        if type(advance_random) is not bool:
            raise TypeError("advance_random must be bool")
        if advance_random and not bool((self._episodes[ids] < (1 << 32) - 1).all()):
            raise OverflowError("Random episode keys exhausted")
        self.simulation.reset(ids, state=state)
        if advance_random:
            self._episodes[ids] += 1

    def sample_environment(self):
        state = self.simulation.read_state()
        wind = torch.zeros_like(state.position_ned)
        for name in self.wind_states:
            wind += self.model.layout.view(state.systems, name)
        return self.environment.sample(
            state,
            self.simulation.time,
            additional_wind=wind,
            cg_dot_body=self.simulation.read_mass_sample().cg_dot,
        )

    def configure_parameters(self, updates, env_ids=None):
        if self.parameters is None:
            raise ValueError("No named writable parameters declared")
        ids = self.simulation.env_indices(env_ids)
        self.parameters.update(
            updates,
            ids,
            physics_steps=self.simulation.physics_steps,
            fault_codes=self.simulation.fault_codes,
        )

    def state_dict(self):
        record = {
            "format": "configured-simulation/v1",
            "simulation": self.simulation.state_dict(),
            "parameters": self.parameters.state_dict()
            if self.parameters is not None
            else None,
            "episodes": self.episodes,
        }
        if self.trim_result is not None:
            record["format"] = "configured-simulation/trim-v1"
            record["trim_controls"] = self.trim_result.controls.clone()
        return record

    def load_state_dict(self, record):
        fields = {"format", "simulation", "parameters", "episodes"}
        expected_format = "configured-simulation/v1"
        if self.trim_result is not None:
            fields.add("trim_controls")
            expected_format = "configured-simulation/trim-v1"
        _fields(record, fields, fields)
        if record["format"] != expected_format:
            raise ValueError("Configured checkpoint format mismatch")
        if self.trim_result is not None:
            # The simulator restores its constructor state. Pair that state
            # with the same trim defaults before committing any live tensors.
            for saved, expected in (
                (record["trim_controls"], self.trim_result.controls),
                (
                    record["simulation"]["initial"],
                    self.simulation.read_initial_state().data,
                ),
            ):
                if (
                    not isinstance(saved, torch.Tensor)
                    or saved.device != expected.device
                    or saved.dtype != expected.dtype
                    or not torch.equal(saved, expected)
                ):
                    raise ValueError("Checkpoint trim operating point mismatch")
        episodes = record["episodes"]
        if (
            not isinstance(episodes, torch.Tensor)
            or episodes.shape != self._episodes.shape
            or episodes.dtype != torch.long
            or episodes.device != self._episodes.device
            or not bool(((episodes >= 0) & (episodes < (1 << 32))).all())
        ):
            raise ValueError("Checkpoint episodes must be uint32-range int64 [N]")
        episodes = episodes.clone()
        if self.parameters is None:
            if record["parameters"] is not None:
                raise ValueError("Unexpected writable parameters")
            checked = None
        else:
            checked = self.parameters.validate_state(record["parameters"])
        # Simulation validates all of its fields before committing. Parameters
        # were already validated; commit into existing storage to preserve views.
        self.simulation.load_state_dict(record["simulation"])
        if checked is not None:
            self.parameters._commit(checked)
        self._episodes.copy_(episodes)


def build_simulation(
    spec,
    num_envs,
    *,
    device="cpu",
    dtype=torch.float32,
    config=None,
    initial_state=None,
    initial_file=None,
):
    """Construct a new independent model/runtime from a strict SI dictionary."""
    cfg = config or SimulationConfig()
    if (
        type(num_envs) is not int
        or num_envs < 1
        or dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("Need positive num_envs and float32/float64")
    device = torch.empty(0, device=device).device
    allowed = {
        "format",
        "model_id",
        "units",
        "controls",
        "mass",
        "environment",
        "components",
        "parameters",
        "functions",
        "seed",
        "identities",
        "fuel",
    }
    _fields(
        spec, allowed, {"format", "model_id", "units", "controls", "mass", "components"}
    )
    if spec["format"] != "generic-flight-model/v1" or spec["units"] != "SI":
        raise ValueError("Generic model requires generic-flight-model/v1 and SI units")
    if not isinstance(spec["model_id"], str) or not spec["model_id"].strip():
        raise ValueError("An explicit model_id is required")
    # Only JSON data is accepted; no dynamic loading or arbitrary executable code.
    encoded = json.dumps(
        spec, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    controls = StateLayout(spec["controls"])

    def batch(value, tail):
        result = torch.tensor(value, device=device, dtype=dtype)
        if result.shape == tuple(tail):
            result = result.expand(num_envs, *tail).clone()
        if result.shape != (num_envs, *tail):
            raise ValueError(
                f"Parameter expected shared {tail} or per-environment {(num_envs, *tail)}"
            )
        return result

    named = spec.get("parameters", {})
    parameter_values = {}
    for name, declaration in named.items():
        _fields(declaration, {"shape", "value"}, {"shape", "value"})
        shape = declaration["shape"]
        if not isinstance(shape, list) or not all(
            type(x) is int and x >= 1 for x in shape
        ):
            raise ValueError(
                "Named parameter shape must be a list of positive dimensions"
            )
        parameter_values[name] = batch(declaration["value"], shape)
    parameters = BatchedParameters(parameter_values) if parameter_values else None
    identity_values = spec.get("identities", list(range(num_envs)))
    if not isinstance(identity_values, list) or not all(
        type(value) is int for value in identity_values
    ):
        raise ValueError("Random identities must be a list of integers")
    identities = torch.tensor(identity_values, device=device, dtype=torch.long)
    if identities.shape != (num_envs,):
        raise ValueError("Random identities must match num_envs")
    random = CounterRandom(spec.get("seed", 0), identities)
    episodes = torch.zeros(num_envs, device=device, dtype=torch.long)

    env = spec.get("environment", {})
    _fields(
        env,
        {
            "origin_altitude",
            "terrain_altitude",
            "steady_wind",
            "shear",
            "gusts",
            "profile",
        },
    )
    shear = env.get("shear")
    shear_values = (None, None, None)
    if shear is not None:
        _fields(
            shear,
            {"reference_height", "exponent", "minimum_height"},
            {"reference_height", "exponent", "minimum_height"},
        )
        shear_values = tuple(
            batch(shear[k], ())
            for k in ("reference_height", "exponent", "minimum_height")
        )
    wind = WindField(
        batch(env.get("steady_wind", [0.0, 0.0, 0.0]), (3,)), *shear_values
    )
    gusts = []
    for gust in env.get("gusts", []):
        _fields(
            gust,
            {"amplitude", "start", "rise", "hold", "fall"},
            {"amplitude", "start", "rise", "hold", "fall"},
        )
        gusts.append(
            CosineGust(
                batch(gust["amplitude"], (3,)),
                *(batch(gust[k], ()) for k in ("start", "rise", "hold", "fall")),
            )
        )
    environment = FlightEnvironment(
        batch(env.get("origin_altitude", 0.0), ()),
        batch(env.get("terrain_altitude", 0.0), ()),
        wind,
        gusts=gusts,
        profile=env.get("profile", "isa"),
    )

    outputs, bindings, components, rotors, wind_states = {}, [], [], [], []
    fuel_spec = spec.get("fuel")
    tanks, fuel_initial, fuel_name = None, None, None
    if "fuel" in spec:
        fuel_keys = {
            "name",
            "flow_model",
            "capacity",
            "unusable",
            "locations",
            "specific_inertia",
            "initial",
            "demand",
        }
        _fields(fuel_spec, fuel_keys, fuel_keys)
        if fuel_spec["flow_model"] != "co-moving-removal":
            raise ValueError("Fuel requires explicit co-moving-removal flow model")
        locations = torch.tensor(fuel_spec["locations"], device=device, dtype=dtype)
        if (
            locations.ndim not in (2, 3)
            or locations.shape[-1] != 3
            or locations.shape[-2] < 1
        ):
            raise ValueError("Fuel locations require [K,3] or [N,K,3]")
        k = locations.shape[-2]
        tanks = FuelTankBank(
            batch(fuel_spec["capacity"], (k,)),
            batch(fuel_spec["unusable"], (k,)),
            batch(fuel_spec["locations"], (k, 3)),
            batch(fuel_spec["specific_inertia"], (k, 3, 3)),
        )
        fuel_name = fuel_spec["name"]
        StateLayout([(fuel_name, 2 * k)])
        fuel_initial = batch(fuel_spec["initial"], (k,))
        if not bool(tanks.valid_contents(fuel_initial).all()):
            raise ValueError("Initial fuel is outside [0,capacity]")
    graph = None
    graph_bindings = {}
    if "functions" in spec:
        declaration = spec["functions"]
        _fields(declaration, {"xml", "bindings", "source_license"}, {"xml", "bindings"})
        graph = FunctionGraph.from_xml(
            declaration["xml"],
            device=device,
            dtype=dtype,
            source_license=declaration.get("source_license"),
        )
        graph_bindings = declaration["bindings"]
        if (
            not isinstance(graph_bindings, dict)
            or set(graph_bindings) != graph.required_properties
        ):
            raise ValueError(
                "Function property bindings must exactly match required_properties"
            )
        if any(
            not isinstance(ref, str) or ref.startswith("function/")
            for ref in graph_bindings.values()
        ):
            raise ValueError(
                "External function bindings must be non-function references"
            )
        bindings.extend((ref, 1) for ref in graph_bindings.values())

    def sample(context):
        extra = torch.zeros_like(context.state.position_ned)
        for name in wind_states:
            extra = extra + context.system(name)
        cg_dot = getattr(context._mass_properties, "cg_dot", torch.zeros_like(extra))
        return environment.sample(
            context.state, context.time, additional_wind=extra, cg_dot_body=cg_dot
        )

    def resolve(ref, context):
        group, name = ref.split("/", 1)
        if group == "control":
            value = controls.view(context.controls, name)
        elif group == "system":
            value = context.system(name)
        elif group == "output":
            value = outputs[name](context)
        elif group == "parameter":
            value = parameters.views[name]
        elif group == "state":
            value = getattr(context.state, name)
        elif group == "fuel":
            memory = context.system(fuel_name)
            value = (
                memory[:, : tanks.num_tanks]
                if name == "contents"
                else memory[:, tanks.num_tanks :]
            )
        elif group == "mass":
            value = (
                context.mass_properties.mass
                if name == "mass"
                else context.mass_properties.cg_body
            )
        elif group == "flight":
            flight = sample(context)
            fields = {
                "airspeed": flight.air.speed,
                "alpha": flight.air.alpha,
                "beta": flight.air.beta,
                "dynamic_pressure": flight.air.dynamic_pressure,
                "density": flight.atmosphere.density,
                "mach": flight.mach,
                "air_velocity_body": flight.air.velocity_body,
            }
            value = fields[name]
        elif group == "function":
            properties = {
                key: resolve(binding, context)[:, 0]
                for key, binding in graph_bindings.items()
            }
            value = graph.evaluate(properties, context.time)[name]
        else:
            raise KeyError(f"Unknown signal group: {group}")
        return value[:, None] if value.ndim == 1 else value

    def bind(binding, width):
        if isinstance(binding, list):
            if len(binding) != width:
                raise ValueError("A scalar-reference list must match signal width")
            readers = [bind(ref, 1) for ref in binding]
            return lambda c: torch.cat([read(c) for read in readers], -1)
        if not isinstance(binding, str) or "/" not in binding:
            raise ValueError("Signals require group/name references")
        bindings.append((binding, width))
        return lambda c: resolve(binding, c)

    def actuator(node, name):
        _fields(
            node,
            {"kind", "name", "width", "tau", "lower", "upper", "rate", "command"},
            {"width", "tau", "lower", "upper", "rate", "command"},
        )
        width = node["width"]
        StateLayout([(name, width)])
        if width < 1:
            raise ValueError("Actuator width must be positive")
        values = [node[k] for k in ("tau", "lower", "upper", "rate")]
        constants = [None if isinstance(v, str) else batch(v, (width,)) for v in values]

        def arguments(mapping):
            result = []
            for value, constant in zip(values, constants):
                if constant is not None:
                    result.append(constant)
                elif value.startswith("parameter/") and parameters is not None:
                    result.append(mapping[value.split("/", 1)[1]])
                else:
                    raise ValueError(
                        "Actuator configuration references must name writable parameters"
                    )
            return result

        def validate(mapping):
            bank = FirstOrderActuatorBank(*arguments(mapping))
            if (bank.num_envs, bank.width) != (num_envs, width):
                raise ValueError("Actuator parameter reference shape mismatch")

        validate(parameters.views if parameters is not None else {})
        if parameters is not None:
            parameters.add_validator(validate)
        command = bind(node["command"], width)
        outputs[name] = lambda c: c.system(name)
        return ContinuousComponent(
            name,
            width,
            lambda c: ComponentOutput(
                derivative=first_order_derivative(
                    c.local_state,
                    command(c),
                    *arguments(parameters.views if parameters is not None else {}),
                )
            ),
        )

    def sampled(node, name, kind):
        common = {"kind", "name", "period_steps", "phase_steps"}
        period, phase = node.get("period_steps", 1), node.get("phase_steps", 0)
        if type(period) is not int or period < 1:
            raise ValueError("Sample period must be a positive integer")
        if kind == "gaussian_wind":
            _fields(
                node, common | {"tau", "sigma", "stream"}, {"tau", "sigma", "stream"}
            )
            gust = GaussianGust(batch(node["tau"], (3,)), batch(node["sigma"], (3,)))
            stream = node["stream"]
            if type(stream) is not int or not 0 <= stream < (1 << 32):
                raise ValueError("Wind stream must be uint32")
            wind_states.append(name)
            outputs[name] = lambda c: c.system(name)
            return SampledComponent(
                name,
                3,
                period,
                lambda c: gust.advance(
                    c.local_state,
                    random.normal(
                        c.ticks, 3, stream=stream, dtype=dtype, episode=episodes
                    ),
                    c.ticks.clamp_max(period).to(dtype) * cfg.dt,
                ),
                phase,
            )
        if kind == "filter":
            _fields(
                node,
                common | {"a", "b", "c", "d", "method", "input"},
                {"a", "b", "c", "d", "input"},
            )
            a, b, c, d = (
                torch.tensor(node[k], device=device, dtype=dtype)
                for k in ("a", "b", "c", "d")
            )
            if min(a.ndim, b.ndim, c.ndim, d.ndim) < 2:
                raise ValueError("Filter matrices need at least two dimensions")
            continuous = LinearStateSpace(
                batch(node["a"], a.shape[-2:]),
                batch(node["b"], b.shape[-2:]),
                batch(node["c"], c.shape[-2:]),
                batch(node["d"], d.shape[-2:]),
            )
            block = continuous.discretize(
                period * cfg.dt, method=node.get("method", "zoh")
            )
            memory_size, output_size, input_size = (
                block.state_size,
                block.output_size,
                block.input_size,
            )
            read = bind(node["input"], input_size)
            advance = lambda memory, value, dt: block.advance(memory, value)
        elif kind == "pid":
            _fields(
                node,
                common
                | {
                    "width",
                    "kp",
                    "ki",
                    "kd",
                    "derivative_tau",
                    "lower",
                    "upper",
                    "error",
                },
                {
                    "width",
                    "kp",
                    "ki",
                    "kd",
                    "derivative_tau",
                    "lower",
                    "upper",
                    "error",
                },
            )
            width = node["width"]
            StateLayout([(name, width)])
            block = PIDController(
                *(
                    batch(node[k], (width,))
                    for k in ("kp", "ki", "kd", "derivative_tau", "lower", "upper")
                )
            )
            memory_size, output_size = block.state_size, width
            read = bind(node["error"], width)
            advance = block.advance
        else:
            _fields(
                node,
                common | {"width", "delay_steps", "input"},
                {"width", "delay_steps", "input"},
            )
            block = DelayLine(node["width"], node["delay_steps"])
            memory_size, output_size = block.state_size, block.width
            read = bind(node["input"], block.width)
            advance = lambda memory, value, dt: block.advance(memory, value)
        outputs[name] = lambda c: c.system(name)[:, memory_size:]

        def update(context):
            memory, output = advance(
                context.local_state[:, :memory_size], read(context), context.interval
            )
            return torch.cat((memory, output), -1)

        return SampledComponent(name, memory_size + output_size, period, update, phase)

    def point_loads(node, name):
        _fields(
            node,
            {"kind", "name", "axes", "points", "thrust", "axial_moments"},
            {"axes", "points", "thrust"},
        )
        axes = torch.tensor(node["axes"], device=device, dtype=dtype)
        if axes.ndim < 2 or axes.shape[-1] != 3:
            raise ValueError("Load axes require [K,3] or [N,K,3]")
        k = axes.shape[-2]
        loads = ThrustArray(batch(node["axes"], (k, 3)), batch(node["points"], (k, 3)))
        thrust = bind(node["thrust"], k)
        moment = bind(node["axial_moments"], k) if "axial_moments" in node else None
        return ContinuousComponent(
            name,
            0,
            lambda c: ComponentOutput(
                wrench=loads.evaluate(
                    thrust(c),
                    c.mass_properties.cg_body,
                    moment(c) if moment is not None else None,
                )
            ),
        )

    def aerodynamics(node, name):
        keys = {
            "area",
            "lengths",
            "reference_point",
            "force_coefficients",
            "moment_coefficients",
        }
        _fields(node, keys | {"kind", "name"}, keys)
        area, lengths, point = (
            batch(node["area"], ()),
            batch(node["lengths"], (3,)),
            batch(node["reference_point"], (3,)),
        )
        if not bool(
            (
                (area > 0)
                & (lengths > 0).all(-1)
                & torch.isfinite(area)
                & torch.isfinite(lengths).all(-1)
                & torch.isfinite(point).all(-1)
            ).all()
        ):
            raise ValueError(
                "Aerodynamic geometry must be finite and area/lengths positive"
            )
        force, moment = (
            bind(node["force_coefficients"], 3),
            bind(node["moment_coefficients"], 3),
        )

        def evaluate(context):
            flight = sample(context)
            return ComponentOutput(
                wrench=coefficient_wrench(
                    flight.air.dynamic_pressure,
                    area,
                    lengths,
                    force(context),
                    moment(context),
                    flight.air.alpha,
                    flight.air.beta,
                    point,
                    context.mass_properties.cg_body,
                )
            )

        return ContinuousComponent(name, 0, evaluate)

    def propulsion(node, name):
        keys = {
            "diameter",
            "axis",
            "location",
            "spin",
            "inertia",
            "ct",
            "cp",
            "stall_torque",
            "no_load_speed",
            "command",
        }
        _fields(node, keys | {"kind", "name"}, keys)

        def table(record):
            _fields(record, {"rows", "values"}, {"rows", "values"})
            return Table1D(
                torch.tensor(record["rows"], device=device, dtype=dtype),
                torch.tensor(record["values"], device=device, dtype=dtype),
            )

        propeller = Propeller(
            batch(node["diameter"], ()),
            batch(node["axis"], (3,)),
            batch(node["location"], (3,)),
            batch(node["spin"], ()),
            batch(node["inertia"], ()),
            table(node["ct"]),
            table(node["cp"]),
        )
        rotor = DynamicPropeller(propeller)
        rotors.append(rotor)
        drive = TorqueSpeedDrive(
            batch(node["stall_torque"], ()), batch(node["no_load_speed"], ())
        )
        command = bind(node["command"], 1)
        outputs[name] = lambda c: rotor.relative_speed(
            c.system(name)[:, 0], c.state.omega_body
        )[:, None]

        def evaluate(context):
            state, cg = context.state, context.mass_properties.cg_body
            flight = sample(context)
            body_to_ned = flight.rotation_for(state)
            point_position = state.position_ned + apply_matrix(
                body_to_ned, propeller.location - cg
            )
            wind = environment.wind_at(point_position, context.time)
            for wind_name in wind_states:
                wind = wind + context.system(wind_name)
            velocity = point_air_velocity(
                state,
                propeller.location[:, None],
                cg,
                wind[:, None],
                body_to_ned=body_to_ned,
            )[:, 0]
            density = flight.atmosphere.density
            relative = rotor.relative_speed(context.local_state[:, 0], state.omega_body)
            result = rotor.evaluate(
                context.local_state[:, 0],
                drive(command(context)[:, 0], relative),
                velocity,
                density,
                cg,
                state.omega_body,
            )
            return ComponentOutput(
                derivative=result.absolute_speed_dot[:, None], wrench=result.wrench
            )

        return ContinuousComponent(name, 1, evaluate)

    def point_contact(node, name):
        keys = {"points", "stiffness", "damping", "friction", "slip_speed", "surface"}
        _fields(node, keys | {"kind", "name"}, keys)
        surface_spec = node["surface"]
        _fields(surface_spec, {"point", "normal", "velocity"}, {"point", "normal"})
        surface = PlaneSurface(
            batch(surface_spec["point"], (3,)),
            batch(surface_spec["normal"], (3,)),
            batch(surface_spec.get("velocity", [0.0, 0.0, 0.0]), (3,)),
        )
        points = torch.tensor(node["points"], device=device, dtype=dtype)
        if points.ndim not in (2, 3) or points.shape[-1] != 3 or points.shape[-2] < 1:
            raise ValueError("Contact points require shared [K,3] or batched [N,K,3]")
        count = points.shape[-2]
        contact = PointContact(
            batch(node["points"], (count, 3)),
            *(
                batch(node[key], (count,))
                for key in ("stiffness", "damping", "friction", "slip_speed")
            ),
            surface=surface,
        )

        def evaluate(context):
            result = contact.evaluate(
                context.state, context.mass_properties.cg_body, context.time
            )
            return ComponentOutput(wrench=result.wrench)

        return ContinuousComponent(name, 0, evaluate)

    if not isinstance(spec["components"], list):
        raise ValueError("Components must be a list")
    stream_ids = [
        node.get("stream")
        for node in spec["components"]
        if isinstance(node, dict) and node.get("kind") == "gaussian_wind"
    ]
    if len(set(stream_ids)) != len(stream_ids):
        raise ValueError("Gaussian wind components require different stream IDs")
    for node in spec["components"]:
        _fields(node, set(node) if isinstance(node, dict) else (), {"name", "kind"})
        name, kind = node["name"], node["kind"]
        if kind == "actuator":
            component = actuator(node, name)
        elif kind in {"filter", "pid", "delay", "gaussian_wind"}:
            component = sampled(node, name, kind)
        elif kind == "point_loads":
            component = point_loads(node, name)
        elif kind == "aerodynamics":
            component = aerodynamics(node, name)
        elif kind == "dynamic_propeller":
            component = propulsion(node, name)
        elif kind == "point_contact":
            component = point_contact(node, name)
        else:
            raise ValueError(f"Unsupported generic component kind: {kind}")
        components.append(component)
    model_id = f"{spec['model_id']}/generic-v1:{digest}/controls:{controls.fingerprint}"
    if tanks is None:
        model = CompositeDynamics(components, model_id=model_id)
    else:
        read_demand = bind(fuel_spec["demand"], tanks.num_tanks)
        model = FuelMassDynamics(
            components, tanks, read_demand, model_id=model_id, fuel_name=fuel_name
        )

    state_fields = {
        "position_ned": 3,
        "velocity_body": 3,
        "quaternion": 4,
        "omega_body": 3,
    }
    flight_fields = {
        "airspeed": 1,
        "alpha": 1,
        "beta": 1,
        "dynamic_pressure": 1,
        "density": 1,
        "mach": 1,
        "air_velocity_body": 3,
    }
    # Output widths are derivable from state slices except dynamic shaft output,
    # whose width is also one. Sampled held outputs occupy the final channels.
    output_widths = {}
    for node in spec["components"]:
        kind, name = node["kind"], node["name"]
        if kind in {"actuator", "pid", "delay"}:
            output_widths[name] = node["width"]
        elif kind == "filter":
            output_widths[name] = torch.tensor(node["c"]).shape[-2]
        elif kind == "gaussian_wind":
            output_widths[name] = 3
        elif kind == "dynamic_propeller":
            output_widths[name] = 1
    groups = {
        "control": dict(controls.specification),
        "system": dict(model.layout.specification),
        "output": output_widths,
        "state": state_fields,
        "flight": flight_fields,
        "mass": {"mass": 1, "cg": 3},
        "fuel": {"contents": tanks.num_tanks, "rate": tanks.num_tanks}
        if tanks is not None
        else {},
        "function": {k: 1 for k in graph.report()["functions"]}
        if graph is not None
        else {},
        "parameter": {
            k: (1 if v.ndim == 1 else v.shape[1])
            for k, v in parameters.views.items()
            if v.ndim <= 2
        }
        if parameters is not None
        else {},
    }
    for ref, width in bindings:
        if not isinstance(ref, str) or "/" not in ref:
            raise ValueError("Signal references require group/name")
        group, name = ref.split("/", 1)
        if group not in groups or groups[group].get(name) != width:
            raise ValueError(f"Unknown or misshaped {width}-wide signal: {ref}")

    mass_spec = spec["mass"]
    _fields(
        mass_spec,
        {"mass", "cg", "inertia", "inertia_convention"},
        {"mass", "cg", "inertia", "inertia_convention"},
    )
    properties = MassProperties(
        batch(mass_spec["mass"], ()),
        batch(mass_spec["cg"], (3,)),
        batch(mass_spec["inertia"], (3, 3)),
    )
    if mass_spec["inertia_convention"] == "locked":
        properties = carrier_mass_properties(properties, rotors)
    elif mass_spec["inertia_convention"] != "carrier":
        raise ValueError("Inertia convention must be locked or carrier")
    if initial_state is not None and initial_file is not None:
        raise ValueError("Choose initial_state or initial_file")
    if initial_file is not None:
        initial_state = InitialStateRecord.from_file(
            initial_file,
            layout=model.layout,
            model_id=model.model_id,
            num_envs=num_envs,
            device=device,
            dtype=dtype,
        ).state
    initial = (
        initial_state
        if initial_state is not None
        else model.layout.new_state(num_envs, device=device, dtype=dtype)
    )
    if tanks is not None and initial_state is None:
        model.layout.view(initial.systems, fuel_name)[:, : tanks.num_tanks] = (
            fuel_initial
        )
    if (
        initial.data.shape != (num_envs, 13 + model.layout.size)
        or initial.data.device != torch.device(device)
        or initial.data.dtype != dtype
    ):
        raise ValueError("Initial state must match model batch/layout/device/dtype")
    simulation = Simulation(
        initial, properties, model=model, model_id=model.model_id, config=cfg
    )
    return ConfiguredSimulation(
        simulation,
        model,
        controls,
        environment,
        parameters,
        random,
        tuple(wind_states),
        episodes,
    )


def simulation_from_file(path, num_envs, **kwargs):
    spec, _ = read_json(path)
    return build_simulation(spec, num_envs, **kwargs)
