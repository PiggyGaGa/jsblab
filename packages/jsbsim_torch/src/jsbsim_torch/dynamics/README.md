# Physical components

Provide atmosphere/wind, local flight quantities, mass/inertia, aerodynamic and propulsion loads, actuator/control helpers and rigid-body equations. Use explicit SI parameters and state, with no aircraft coefficients, rewards, episode policy or training framework.

Continuous memory belongs to common runtime state; discrete filters/PID/delay are pure transitions called only at sampled boundaries. Dynamic fixed-axis rotors use absolute axial speed and carrier inertia; do not duplicate axial inertia or fixed-RPM reaction torque. OU gusts and calibrated torque envelopes have explicit scope and do not imply complete upstream model equivalence.

Contracts: [core physics](../../../../../requirements/13-generic-backend.md) and [generic extensions](../../../../../requirements/17-generic-runtime-and-models.md). Progress and verification belong in [the status ledger](../../../../../requirements/implementation-status.md).

Traceability: FDM-001–014 declared subsets, BKE-021–024, ARC-011; TST-223/321–324 and physical regression; CHG-022.
