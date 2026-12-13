"""Aircraft XML sources and strict generic model assembly."""

from .aircraft_parameters import (
    AircraftGeometry,
    AircraftParameters,
    read_aircraft_parameters,
)
from .aircraft_xml import AircraftXml, XmlDocument, load_aircraft_xml
from .assembly import ConfiguredSimulation, build_simulation, simulation_from_file
from .expressions import FunctionGraph, UnsupportedModelError
from .initialization import InitialStateRecord, state_from_euler
from .piston_aircraft import build_piston_aircraft_simulation
from .piston_xml import PistonEngineDefinition, read_piston_engines
from .propeller_xml import FixedPitchPropellerDefinition, read_fixed_pitch_propellers

__all__ = [
    "AircraftGeometry",
    "AircraftParameters",
    "AircraftXml",
    "ConfiguredSimulation",
    "FixedPitchPropellerDefinition",
    "FunctionGraph",
    "InitialStateRecord",
    "PistonEngineDefinition",
    "UnsupportedModelError",
    "XmlDocument",
    "build_piston_aircraft_simulation",
    "build_simulation",
    "load_aircraft_xml",
    "read_aircraft_parameters",
    "read_fixed_pitch_propellers",
    "read_piston_engines",
    "simulation_from_file",
    "state_from_euler",
]
