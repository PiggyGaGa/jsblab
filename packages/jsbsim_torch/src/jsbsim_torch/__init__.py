"""Generic PyTorch batch flight dynamics; JSBSim migration baseline 1.3.3.

Implementation status and scope: requirements/13-generic-backend.md.
No complete aircraft model or whole-JSBSim compatibility is claimed.
"""

from .dynamics import FlightState, MassProperties, ModelOutput, Wrench
from .sim import Simulation, SimulationConfig

__version__ = "1.3.3"
__all__ = [
    "FlightState",
    "MassProperties",
    "ModelOutput",
    "Simulation",
    "SimulationConfig",
    "Wrench",
]
