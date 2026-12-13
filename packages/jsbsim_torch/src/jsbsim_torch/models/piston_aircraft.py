"""Compose the shared piston, propeller, and co-moving fuel components from XML."""

import hashlib
import json
from collections.abc import Mapping

import torch
from torch import Tensor

from ..dynamics.auxiliary import FlightEnvironment, FlightSample, point_air_velocity
from ..dynamics.piston import PistonDemand, PistonEngine
from ..dynamics.shaft import DynamicPropeller, carrier_mass_properties
from ..dynamics.state import FlightState, Wrench
from ..dynamics.wind import WindField
from ..math._checks import tensor
from ..math.rotation import rotate
from ..sim.composition import (
    ComponentOutput,
    ContinuousComponent,
    StageContext,
    StateLayout,
)
from ..sim.fuel import RoutedFuelMassDynamics
from ..sim.random import CounterRandom
from ..sim.simulation import Simulation, SimulationConfig
from .aerodynamics_xml import AirborneAerodynamics
from .aircraft_parameters import read_aircraft_parameters
from .aircraft_xml import AircraftXml
from .assembly import ConfiguredSimulation
from .piston_xml import read_piston_engines
from .propeller_xml import read_fixed_pitch_propellers


class _PistonPowertrain:
    shaft_name = "shaft"
    fuel_delivery_name = "fuel_delivery"

    def __init__(
        self,
        engines: tuple[PistonEngine, ...],
        rotors: tuple[DynamicPropeller, ...],
        environment: FlightEnvironment,
        aerodynamics: AirborneAerodynamics | None,
    ):
        self.engines, self.rotors, self.environment = engines, rotors, environment
        self.aerodynamics = aerodynamics
        count = len(engines)
        surfaces = (
            ()
            if aerodynamics is None
            else tuple((name, 1) for name in aerodynamics.controls)
        )
        self.controls = StateLayout(
            (("throttle", count), ("mixture", count), *surfaces)
        )
        self.component = ContinuousComponent(self.shaft_name, count, self.evaluate)

    def _engine_demands(
        self, context: StageContext, flight: FlightSample
    ) -> tuple[PistonDemand, ...]:
        omega = context.system(self.shaft_name)
        body_rate = context.state.omega_body
        throttle = self.controls.view(context.controls, "throttle")
        mixture = self.controls.view(context.controls, "mixture")
        return tuple(
            engine.demand(
                rotor.relative_speed(omega[:, i], body_rate),
                throttle[:, i],
                mixture[:, i],
                flight.atmosphere.pressure,
                flight.atmosphere.temperature,
                flight.mach,
            )
            for i, (engine, rotor) in enumerate(
                zip(self.engines, self.rotors, strict=True)
            )
        )

    def demand(self, context: StageContext) -> Tensor:
        flight = self.environment.sample(context.state, context.time)
        return torch.stack(
            [demand.fuel_rate for demand in self._engine_demands(context, flight)], -1
        )

    def evaluate(self, context: StageContext) -> ComponentOutput:
        state = context.state
        flight = self.environment.sample(state, context.time)
        cg = context.mass_properties.cg_body
        delivery = context.system(self.fuel_delivery_name)
        wrench = Wrench.zeros_like(state)
        shaft_rates = []
        induced = []
        for i, (engine, rotor, demand) in enumerate(
            zip(
                self.engines,
                self.rotors,
                self._engine_demands(context, flight),
                strict=True,
            )
        ):
            output = engine.evaluate(demand, fuel_delivery=delivery[:, i])
            location = rotor.propeller.location
            point = state.position_ned + rotate(state.quaternion, location - cg)
            wind = self.environment.wind_at(point, context.time)
            velocity = point_air_velocity(state, location[:, None], cg, wind[:, None])[
                :, 0
            ]
            shaft = rotor.evaluate(
                context.local_state[:, i],
                output.shaft_torque,
                velocity,
                flight.atmosphere.density,
                cg,
                state.omega_body,
                speed_of_sound=flight.atmosphere.speed_of_sound,
            )
            shaft_rates.append(shaft.absolute_speed_dot)
            induced.append(shaft.induced_velocity)
            wrench = wrench + shaft.wrench
        if self.aerodynamics is not None:
            wrench = wrench + self.aerodynamics.evaluate(
                context, flight, self.controls, tuple(induced)
            )
        return ComponentOutput(derivative=torch.stack(shaft_rates, -1), wrench=wrench)


def build_piston_aircraft_simulation(
    aircraft: AircraftXml,
    initial_body: FlightState,
    *,
    initial_shaft_speed: Tensor,
    initial_fuel: Tensor | None = None,
    config: SimulationConfig | None = None,
    locked_surfaces: Mapping[str, float] | None = None,
    seed: int = 0,
) -> ConfiguredSimulation:
    """Build a powered rigid body from direct-drive piston/propeller XML.

    Input body state has zero subsystem columns, with altitude MSL equal to
    negative position down. Initial shaft speeds [N,E] are positive relative
    rad/s in engine order. Fuel [N,K] is in kg and defaults to XML contents.
    Supplying locked_surfaces enables airborne XML aerodynamics and controls.
    The runtime integrates shaft and fuel alongside the body in still air.
    """
    if initial_body.systems.shape[1] != 0:
        raise ValueError("Initial body state must have zero subsystem columns.")
    num_envs = initial_body.data.shape[0]
    options = {"device": initial_body.data.device, "dtype": initial_body.data.dtype}
    definitions = read_piston_engines(aircraft)
    if not definitions:
        raise ValueError("A piston aircraft simulation requires at least one engine.")
    tensor(
        initial_shaft_speed,
        (num_envs, len(definitions)),
        initial_body.data,
        "Initial shaft speed",
    )
    if not bool(
        (torch.isfinite(initial_shaft_speed) & (initial_shaft_speed > 0)).all()
    ):
        raise ValueError(
            "A running piston aircraft requires positive initial shaft speed."
        )

    parameters = read_aircraft_parameters(aircraft)
    fuel = parameters.build_fuel_bank(num_envs, **options)
    if fuel is None:
        raise ValueError("A piston aircraft simulation requires liquid fuel tanks.")
    tanks, xml_fuel = fuel
    contents = xml_fuel if initial_fuel is None else initial_fuel
    if not bool(tanks.valid_contents(contents).all()):
        raise ValueError("Initial fuel contents must be within tank capacities.")
    engines = tuple(
        PistonEngine(definition.parameters, **options) for definition in definitions
    )
    rotors = tuple(
        DynamicPropeller(definition.build_propeller(num_envs, **options))
        for definition in read_fixed_pitch_propellers(aircraft)
    )
    dry_carrier = carrier_mass_properties(
        parameters.build_dry_mass(num_envs, **options), rotors
    )
    zero = initial_body.data.new_zeros(num_envs)
    environment = FlightEnvironment(
        zero, zero, WindField(torch.zeros_like(initial_body.position_ned))
    )
    aerodynamics = (
        None
        if locked_surfaces is None
        else AirborneAerodynamics(
            aircraft,
            parameters.geometry,
            environment,
            locked_surfaces,
            len(definitions),
        )
    )
    powertrain = _PistonPowertrain(engines, rotors, environment, aerodynamics)
    components = (
        (powertrain.component,)
        if aerodynamics is None
        else (powertrain.component, aerodynamics.component)
    )
    digests = (
        aircraft.aircraft.sha256,
        *sorted({doc.sha256 for doc in aircraft.references.values()}),
    )
    surface_record = None if locked_surfaces is None else dict(locked_surfaces)
    model_record = json.dumps(
        (digests, surface_record), sort_keys=True, allow_nan=False
    )
    source_id = hashlib.sha256(model_record.encode("ascii")).hexdigest()
    model = RoutedFuelMassDynamics(
        components,
        tanks,
        powertrain.demand,
        (definition.feeds for definition in definitions),
        model_id=f"piston-aircraft/{source_id}",
        delivery_name=powertrain.fuel_delivery_name,
    )

    initial = model.layout.new_state(num_envs, **options)
    initial.data[:, :13] = initial_body.data
    shaft = model.layout.view(initial.systems, powertrain.shaft_name)
    for i, rotor in enumerate(rotors):
        shaft[:, i] = rotor.absolute_speed(
            initial_shaft_speed[:, i], initial_body.omega_body
        )
    model.layout.view(initial.systems, model.fuel_name)[:, : tanks.num_tanks] = contents
    simulation = Simulation(
        initial, dry_carrier, model=model, model_id=model.model_id, config=config
    )
    identities = torch.arange(num_envs, device=simulation.device, dtype=torch.long)
    return ConfiguredSimulation(
        simulation,
        model,
        powertrain.controls,
        environment,
        None,
        CounterRandom(seed, identities),
        (),
        torch.zeros_like(identities),
    )
