# Physical components

Provide atmosphere/wind, local flight quantities, mass/inertia, aerodynamic and propulsion loads, actuator/control helpers and rigid-body equations. Use explicit SI parameters and state, with no aircraft coefficients, rewards, episode policy or training framework.

terrain.py supplies signed queries against batched translating planes; contact.py supplies unilateral compliant point/skid loads with regularized friction. Body geometry shares the CG datum, and plane coordinates use local NED. This force-law subset does not include wheel/static-friction constraints. Contract: [ground contact](../../../../../requirements/19-generic-ground-contact.md). Traceability: BKE-027/028, FDM-012, TST-225/330/331, CHG-026.

fuel.py supplies bounded reservoir operations and dry-plus-fuel mass samples. Fixed-distribution co-moving removal has explicit momentum and moving-CG-label kinematics; distinguish material velocity from CG position rate. Reuse mass.py's parallel-axis kernel and rigid_body.py's declared stage-sample branch. Contract: [fuel and variable mass](../../../../../requirements/21-fuel-and-variable-mass.md). Traceability: BKE-030/031, FDM-010, TST-227/335/336, CHG-035.

Continuous memory belongs to common runtime state; discrete filters/PID/delay are pure transitions called only at sampled boundaries. Dynamic fixed-axis rotors use absolute axial speed and carrier inertia; do not duplicate axial inertia or fixed-RPM reaction torque. OU gusts and calibrated torque envelopes have explicit scope and do not imply complete upstream model equivalence.

Contracts: [core physics](../../../../../requirements/13-generic-backend.md) and [generic extensions](../../../../../requirements/17-generic-runtime-and-models.md). Progress and verification belong in [the status ledger](../../../../../requirements/implementation-status.md).

Traceability: FDM-001–014 declared subsets, BKE-021–024, ARC-011; TST-223/321–324 and physical regression; CHG-022.
