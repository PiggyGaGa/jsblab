# Simulation runtime

Own batched physical state, effective mass parameters, clocks, faults, reset and snapshots. Continuous components read the same RK4 stage. Sampled components update explicit named memory at integer-step periods/phases, then hold during RK stages. A failed substep commits neither physical nor sampled state.

CounterRandom uses explicit identity/counter/stream/episode inputs without global RNG state. BatchedParameters exposes validated reset-boundary updates; combined model checkpoints also preserve parameters and episodes. Continuous-only users retain the basic Simulation API.

FuelMassDynamics keeps contents/held flow in common state and supplies stage gross mass/CG/inertia. Fuel preparation, RK integration, roundoff finalization and sampled memory share one row transaction; reset/load validate fuel domains before committing. Gross readers and dry base-parameter readers are distinct. Contract: [fuel lifecycle](../../../../../requirements/21-fuel-and-variable-mass.md). Traceability: BKE-032, FDM-010, SIM-004/005/007/011, TST-227/337/338, CHG-035.

Contracts: [composition](../../../../../requirements/15-generic-composition.md) and [runtime/model assembly](../../../../../requirements/17-generic-runtime-and-models.md). Progress and verification belong in [the status ledger](../../../../../requirements/implementation-status.md).

Traceability: SIM-001–012, BKE-013/016/020/024/025, ARC-011; TST-223/320/325–327 and existing runtime regression; CHG-022.
