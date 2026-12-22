"""Airborne JSBSim aerodynamic functions, controls, and wind-axis forces."""

from collections.abc import Mapping

import torch
from torch import Tensor

from ..dynamics.auxiliary import FlightEnvironment, FlightSample
from ..dynamics.state import Wrench
from ..math.rotation import apply_matrix, wind_to_body
from ..math.units import FT_TO_M, LBF_TO_N, SLUG_TO_KG
from ..profiling import physics_phase
from ..sim.composition import (
    SampledComponent,
    SampledContext,
    StageContext,
    StateLayout,
)
from ._jsbsim_values import _child, _required, _value
from .aircraft_parameters import AircraftGeometry
from .aircraft_xml import AircraftXml
from .expressions import FunctionGraph, UnsupportedModelError
from .flight_control_xml import FlightControls

_AXES = ("DRAG", "SIDE", "LIFT", "ROLL", "PITCH", "YAW")


class AirborneAerodynamics:
    """Compile the loaded XML's native force/moment expressions once."""

    history_name = "aero_history"

    def __init__(
        self,
        aircraft: AircraftXml,
        geometry: AircraftGeometry,
        environment: FlightEnvironment,
        locked_surfaces: Mapping[str, float],
        engine_count: int,
    ):
        self.environment = environment
        self.geometry = geometry
        self.fcs = FlightControls(
            _required(aircraft.aircraft.root, "flight_control"), locked_surfaces
        )
        root = _required(aircraft.aircraft.root, "aerodynamics")
        allowed = {"function", "axis", "hysteresis_limits", "alphalimits"}
        if any(child.tag not in allowed for child in root):
            raise UnsupportedModelError("Unsupported aerodynamic declaration.")
        functions = list(root.findall("function"))
        axes = {}
        for axis in root.findall("axis"):
            name = axis.get("name", "")
            if name not in _AXES or name in axes or set(axis.attrib) != {"name"}:
                raise UnsupportedModelError(
                    f"Unsupported or repeated aerodynamic axis {name!r}."
                )
            if any("apply_at_cg" in function.attrib for function in axis):
                raise UnsupportedModelError(
                    "Aerodynamic forces must use the common reference point."
                )
            axes[name] = tuple(function.get("name", "") for function in axis)
            functions.extend(axis)
        self._axes = tuple(axes.get(name, ()) for name in _AXES)
        self.graph = FunctionGraph(
            functions, device=environment.origin.device, dtype=environment.origin.dtype
        )
        hysteresis = _child(root, "hysteresis_limits")
        self._stall = None
        if hysteresis is not None:
            unit = hysteresis.get("unit", "RAD")
            low = _value(hysteresis, "min", unit, "RAD")
            high = _value(hysteresis, "max", unit, "RAD")
            if low >= high:
                raise ValueError("Aerodynamic hysteresis thresholds must increase.")
            self._stall = low, high
        aero_reference = geometry.locations_frd_m.get("AERORP")
        if aero_reference is None:
            raise ValueError(
                "Airborne aerodynamic assembly requires an AERORP location."
            )
        self._reference = environment.origin.new_tensor(aero_reference).expand(
            environment.origin.numel(), -1
        )
        self._induced_keys = tuple(
            "propulsion/engine/prop-induced-velocity_fps"
            if index == 0
            else f"propulsion/engine[{index}]/prop-induced-velocity_fps"
            for index in range(engine_count)
        )
        self.controls = tuple(self.fcs.inputs)
        placeholders = torch.zeros_like(environment.origin)
        keys = (
            self._properties(
                placeholders,
                placeholders,
                placeholders,
                placeholders,
                placeholders,
                placeholders[:, None].expand(-1, 3),
                placeholders[:, None].expand(-1, 3),
                placeholders,
                placeholders,
                (placeholders,) * engine_count,
            ).keys()
            | self.fcs.outputs
        )
        missing = self.graph.required_properties - keys
        if (
            "fcs/mag-elevator-pos-rad" in self.graph.required_properties
            and "fcs/elevator-pos-rad" not in self.fcs.outputs
        ):
            missing |= {"fcs/elevator-pos-rad"}
        if missing:
            raise UnsupportedModelError(
                f"Unbound airborne aerodynamic properties: {sorted(missing)}."
            )
        self.component = SampledComponent(self.history_name, 3, 1, self._sample_history)

    def _sample_history(self, context: SampledContext) -> Tensor:
        alpha = self.environment.angle_of_attack(context.state, context.time)
        previous, _, stall = context.local_state.unbind(-1)
        assert context.ticks is not None
        alpha_rate = torch.where(
            context.ticks > 0, (alpha - previous) / context.interval, 0.0
        )
        if self._stall is not None:
            low, high = self._stall
            stall = torch.where(alpha > high, 1.0, torch.where(alpha < low, 0.0, stall))
        return torch.stack((alpha, alpha_rate, stall), -1)

    def _properties(
        self,
        alpha,
        alpha_rate,
        beta,
        speed,
        pressure,
        velocity_body,
        rates,
        density,
        height_over_span,
        induced,
    ) -> dict[str, Tensor]:
        area = self.geometry.wing_area_m2
        span = self.geometry.wingspan_m
        chord = self.geometry.chord_m
        inverse_two_speed = torch.where(speed > 0, 0.5 / speed, 0.0)
        result = {
            "aero/alpha-rad": alpha,
            "aero/alphadot-rad_sec": alpha_rate,
            "aero/beta-rad": beta,
            "aero/mag-beta-rad": beta.abs(),
            "aero/bi2vel": span * inverse_two_speed,
            "aero/ci2vel": chord * inverse_two_speed,
            "aero/h_b-mac-ft": height_over_span,
            "aero/qbar-psf": pressure * (FT_TO_M**2 / LBF_TO_N),
            "atmosphere/rho-slugs_ft3": density * (FT_TO_M**3 / SLUG_TO_KG),
            "metrics/Sw-sqft": torch.full_like(alpha, area / FT_TO_M**2),
            "metrics/bw-ft": torch.full_like(alpha, span / FT_TO_M),
            "metrics/cbarw-ft": torch.full_like(alpha, chord / FT_TO_M),
            "velocities/p-aero-rad_sec": rates[:, 0],
            "velocities/q-aero-rad_sec": rates[:, 1],
            "velocities/r-aero-rad_sec": rates[:, 2],
            "velocities/u-aero-fps": velocity_body[:, 0] / FT_TO_M,
            "aero/stall-hyst-norm": torch.zeros_like(alpha),
            "fcs/mag-elevator-pos-rad": torch.zeros_like(alpha),
        }
        for key, induced_speed in zip(self._induced_keys, induced, strict=True):
            result[key] = induced_speed / FT_TO_M
        return result

    def _surface_properties(self, commands: Tensor, layout: StateLayout):
        """The XML subset here is feedforward with fixed position locks."""
        values = self.fcs.evaluate(
            {name: layout.view(commands, name)[:, 0] for name in self.controls},
            commands.new_empty((commands.shape[0],)),
        )
        if "fcs/mag-elevator-pos-rad" in self.graph.required_properties:
            values["fcs/mag-elevator-pos-rad"] = values["fcs/elevator-pos-rad"].abs()
        return values

    def evaluate(
        self,
        context: StageContext,
        flight: FlightSample,
        controls: StateLayout,
        induced: tuple[Tensor, ...],
    ) -> Wrench:
        state, air = context.state, flight.air
        _, alpha_rate, stall = context.system(self.history_name).unbind(-1)
        cg = context.mass_properties.cg_body
        body_to_ned = flight.rotation_for(state)
        surfaces = context.map_controls(self._surface_properties, controls)
        return self._loads(
            air,
            flight.atmosphere.density,
            flight.height_agl,
            body_to_ned,
            cg,
            state.omega_body,
            alpha_rate,
            stall,
            induced,
            surfaces,
        )

    @physics_phase("Aerodynamics", kernel=True)
    def _loads(
        self,
        air,
        density,
        height_agl,
        body_to_ned,
        cg,
        rates,
        alpha_rate,
        stall,
        induced,
        surfaces,
    ) -> Wrench:
        """Fuse XML-derived properties, expression graph and wrench reduction.

        Stage-dependent tensors and the held surface map are explicit inputs.
        The graph topology is fixed by the XML loader.
        """
        height = height_agl - apply_matrix(body_to_ned, self._reference - cg)[:, 2]
        properties = self._properties(
            air.alpha,
            alpha_rate,
            air.beta,
            air.speed,
            air.dynamic_pressure,
            air.velocity_body,
            rates,
            density,
            height / self.geometry.wingspan_m,
            induced,
        )
        properties.update(surfaces)
        properties["aero/stall-hyst-norm"] = stall
        outputs = self.graph.evaluate(properties, air.alpha)
        zeros = torch.zeros_like(air.alpha)
        drag, side, lift, roll, pitch, yaw = (
            sum((outputs[name] for name in axis), zeros) for axis in self._axes
        )
        force_wind = torch.stack((-drag, side, -lift), -1) * LBF_TO_N
        force = (wind_to_body(air.alpha, air.beta) @ force_wind.unsqueeze(-1)).squeeze(
            -1
        )
        moment = torch.stack((roll, pitch, yaw), -1) * (LBF_TO_N * FT_TO_M)
        return Wrench.at_point(force, self._reference, cg, moment)
