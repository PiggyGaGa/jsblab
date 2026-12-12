"""Local, nonrotating-frame six-DOF equations (FDM-001, NUM-004/006).

Equivalent to the zero-planet-rate specialization of FGAccelerations, not
JSBSim's rotating-Earth propagator. No inverse matrix or per-environment loop.
"""

import torch

from ..math.rotation import inverse_rotate, quaternion_derivative, rotate
from .mass import MassProperties
from .state import FlightState, ModelOutput


def derivative(state: FlightState, properties: MassProperties, output: ModelOutput,
               gravity_ned: torch.Tensor) -> torch.Tensor:
    velocity, omega = state.velocity_body, state.omega_body
    angular_momentum = (properties.inertia @ omega.unsqueeze(-1)).squeeze(-1)
    rhs = output.wrench.moment_body - torch.linalg.cross(omega, angular_momentum)
    # check_errors=False avoids a device->host error check in the hot path.
    angular_accel = torch.linalg.solve_ex(properties.inertia, rhs.unsqueeze(-1), check_errors=False).result.squeeze(-1)
    linear_accel = (output.wrench.force_body / properties.mass[:, None]
                    + inverse_rotate(state.quaternion, gravity_ned)
                    - torch.linalg.cross(omega, velocity))
    return torch.cat((rotate(state.quaternion, velocity), linear_accel,
                      quaternion_derivative(state.quaternion, omega), angular_accel,
                      output.systems_dot), dim=-1)
