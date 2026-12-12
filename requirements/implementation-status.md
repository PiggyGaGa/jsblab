# Requirement implementation status

This ledger separates implementation progress from README documentation. Code written, tests prepared, and tests passed are different states. User-provided results are evidence only for the corresponding implementation revision; they do not automatically cover later edits.

## Current boundary

- CHG-022 implements the generic feature-list subsets below. All new behavior is **unverified**.
- After the CHG-022 deferral, the user requested verification scripts. CHG-023 supplies 74 methods for TST-320–328 and reporting runner TST-329. All are **Pending user execution**; no existing scripts were rerun.
- CHG-020 records 94 user-executed tests passing in 5.305 s. Device, dependency versions and tested-source digest were not supplied. [Archived evidence](test-results/2026-12-12-generic-backend-94-tests.md).
- CHG-021 added 22 test methods in two files, producing 116 existing methods. No execution evidence for that revision or subsequent CHG-022 changes has been supplied.
- CHG-023 brings expected full discovery to 190 methods. This is a static count, not a passing result. Commands, resources and artifacts are in [verification contract 18](18-generic-verification.md).
- Native generation/comparison TST-312/313, isolated-package TST-109, benchmark TST-310 and explicit device acceptance remain pending.

## Generic backend matrix

| Requirements | Implementation scope | Implementation state | Verification state |
| --- | --- | --- | --- |
| NUM-001–008/010, BKE-013/014 | Units, rotations, 1D/2D tables, rigid-body dynamics, mass, atmosphere, coefficients, prescribed-speed propeller, controls, expressions and RK4 runtime. | Code written; active subsets documented in contract 13. | Historical CHG-020 results exist; changed code/exports require regression. Complete requirement sets are not accepted. |
| BKE-015 | Explicit atmosphere profile, offline native generator and comparator. | Code written. | Profile/format tests passed at CHG-020; native build/export/comparison unverified. |
| BKE-016–018 | Named continuous composition, actuator bank, point loads and thrust arrays. | Code written. | Historical CHG-020 results; CHG-022 composition/runtime changes need regression. |
| BKE-019 | 3D lookup and strict layered XML, including different grids. | Code and 22 test methods written. | Pending user execution; no result supplied. |
| BKE-020 | CounterRandom identity/counter/stream/episode streams using Philox4x32-10. | Code written, CHG-022. | TST-320: 8 methods delivered, pending user execution. |
| BKE-021 | Steady/shear/cosine wind, OU memory and environment sampling. | Code written, CHG-022. | TST-321: 7 methods delivered, pending user execution. |
| BKE-022 | Rotational point inflow, Mach and normalized rates. | Code written, CHG-022. | TST-322: 6 methods delivered, pending user execution. |
| BKE-023 | Dynamic fixed-axis propeller, torque envelope and carrier inertia. | Code written, CHG-022. | TST-323: 8 methods delivered, pending user execution. |
| BKE-024 | Sampled scheduling, state-space/PID/delay and nonlinear helpers. | Code written, CHG-022. | TST-324/325: 18 methods delivered, pending user execution. |
| BKE-025 | Strict SI assembly, signal validation, reset-boundary parameters and combined checkpoints. | Code written, CHG-022. | TST-326/327: 19 methods delivered, pending user execution. |
| BKE-026 | Euler initialization and attributed offline state/trim ingestion. | Code written, CHG-022. Native solving/conversion exporter not implemented. | TST-328: 8 methods delivered, pending user execution. |

## Later scope

Contact/landing gear/friction, fuel and moving-CG dynamics, global Earth coordinates/rotation, complete engine/FCS/XML coverage, Dryden/von Karman turbulence, rotor interference, compile and multi-GPU remain subsequent work. Aircraft-specific assets, task environments and the rsl-rl adapter are outside this backend increment.

Manual review TST-223 covers this ledger and the [CHG-022 contract](17-generic-runtime-and-models.md). Requirement/test links remain in [test.md](test.md); implementation rationale and sources are in [changes.md](changes.md). No new pass claim is made.
