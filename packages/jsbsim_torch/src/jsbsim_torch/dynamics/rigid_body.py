"""Local, nonrotating-frame six-DOF equations (FDM-001, NUM-004/006).

Constant-mass equations correspond to zero-planet-rate FGAccelerations. The
explicit co-moving fuel subset is documented in contract 21, not claimed as
native variable-mass equivalence. No inverse matrix or per-environment loop.
"""

import torch

from ..math.rotation import apply_matrix, quaternion_derivative
from ..profiling import physics_phase
from .mass import MassProperties, MassPropertiesSample
from .state import FlightState, ModelOutput


def derivative(
    state: FlightState,
    properties: MassProperties | MassPropertiesSample,
    output: ModelOutput,
    gravity_ned: torch.Tensor,
) -> torch.Tensor:
    return rigid_body_rates(
        state.velocity_body,
        state.omega_body,
        state.quaternion,
        state.body_to_ned,
        properties,
        output,
        gravity_ned,
    )


@physics_phase("Rigid body dynamics", kernel=True)
def rigid_body_rates(
    velocity, omega, quaternion, body_to_ned, properties, output, gravity_ned
):
    angular_momentum = (properties.inertia @ omega.unsqueeze(-1)).squeeze(-1)
    rhs = output.wrench.moment_body - torch.linalg.cross(omega, angular_momentum)
    # check_errors=False avoids a device->host error check in the hot path.
    angular_accel = torch.linalg.solve_ex(
        properties.inertia, rhs.unsqueeze(-1), check_errors=False
    ).result.squeeze(-1)
    linear_accel = (
        output.wrench.force_body / properties.mass[:, None]
        + apply_matrix(body_to_ned.transpose(-1, -2), gravity_ned)
        - torch.linalg.cross(omega, velocity)
    )
    position_velocity = velocity
    if isinstance(properties, MassPropertiesSample):
        # Co-moving outflow carries the inertia-rate angular momentum, so no
        # artificial -I_dot*omega torque is added. The instantaneous CG label
        # moves within the rigid field: P_C_dot=R*(V_C+cg_dot).
        position_velocity = velocity + properties.cg_dot
        linear_accel = linear_accel + torch.linalg.cross(omega, properties.cg_dot)
    return torch.cat(
        (
            apply_matrix(body_to_ned, position_velocity),
            linear_accel,
            quaternion_derivative(quaternion, omega),
            angular_accel,
            output.systems_dot,
        ),
        dim=-1,
    )
