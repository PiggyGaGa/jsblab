"""Generic PyTorch batch flight dynamics; JSBSim migration baseline 1.3.3.

Implementation status and scope: requirements/13-generic-backend.md.
No complete aircraft model or whole-JSBSim compatibility is claimed.
"""

from .compilation import PhysicsMode
from .dynamics import FlightState, MassProperties, ModelOutput, Wrench
from .profiling import PhysicsProfiler, physics_region
from .sim import Simulation, SimulationConfig

__version__ = "1.3.3"
__all__ = [
    "FlightState",
    "MassProperties",
    "ModelOutput",
    "PhysicsMode",
    "PhysicsProfiler",
    "Simulation",
    "SimulationConfig",
    "Wrench",
    "physics_region",
]
