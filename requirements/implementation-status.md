# Requirement implementation status

This ledger separates implementation progress from README documentation. Code written, tests prepared, and tests passed are different states. User-provided results are evidence only for the corresponding implementation revision; they do not automatically cover later edits.

## Current boundary

- **Milestone 1 Passed**, CHG-045. The user completed the CPU (`cpu.QpJz4b`), CUDA (`cuda.MOmZll`), and corrected independent installation (`isolated.oEazGX`) runs. All 23 environment/PPO tests, 245 backend tests on each device, 12 metrics in each native cell, both throughput baselines, and the independent runtime probe Passed. TST-228 and TST-229 Passed static review. [Milestone 1 evidence](test-results/2026-12-12-milestone1.md).
- TST-109's corrected run Passed in 1.471 s and the two initial package-path failures remain in the record (CHG-044/045). The isolated source manifest differs from the CPU/CUDA manifests only in the corrected test. [Isolation log](test-results/2026-12-12-milestone1/isolated-oEazGX/isolated-backend.log).
- **Milestone 2 Planned.** C172P model integration, the JSBGym reference task, training, evaluation, and inference retain their own acceptance criteria. [Milestone 2 scope](23-generic-milestone.md#milestone-2--c172-training-and-inference).
- **Initial jsblab environment port CPU verification Passed**, CHG-040. All seven tests completed in 0.078 s of unittest time. This includes five native batched environment tests (TST-339) and two rsl-rl VecEnv and rollout storage tests (TST-340). [CPU test log](test-results/2026-12-12-jsblab-env-cpu.log).
- The first jsblab CPU invocation **Failed during test discovery** from `thirdparty/`, CHG-039. The root-anchored command subsequently completed all seven tests. [Original traceback](test-results/2026-12-12-jsblab-env-discovery-failed.log).
- **Full fuel-increment regression Passed on CPU and CUDA: 245/245 each**, CHG-036/037. The targeted 31-method CPU run also Passed. CPU/CUDA unittest durations are 14.711 s /38.018 s with zero failures, errors, or skips and matching source-set records. Those runs cover the CHG-035 backend snapshot. CHG-044 later passed the updated constant-mass native regression. [CPU evidence](test-results/2026-12-12-fuel-cpu-verification.md). [RTX-3060 CUDA evidence](test-results/2026-12-12-fuel-cuda-verification.md).
- CHG-035 adds bounded reservoirs, stage gross mass/CG/inertia and co-moving-removal runtime/assembly. [Contract/equations/commands](21-fuel-and-variable-mass.md). Full discovery is 245 and generic selection 129. Earlier CPU/CUDA/native passes below retain their historical source scope; CHG-036 supplies current shared-code CPU regression.
- **Native comparison matrix Passed: 4/4 CPU/CUDA x float32/float64 cells, 12/12 metrics each**, CHG-032–034 / TST-313/334. Zero failed/nonfinite elements, original tolerances, matching native-reference/backend digests. [Complete matrix, reports and errors](test-results/2026-12-12-native-comparison-matrix.md). The planned CUDA/native stage is complete for its declared scope.
- CHG-031 confirms **all 214 CUDA methods Passed** on cuda:0 / NVIDIA GeForce RTX 3060, unittest duration 32.540 s, zero failures/errors/skips. The Python source-set digest matches the complete CPU run. [CUDA and native-generation evidence](test-results/2026-12-12-cuda-and-native-generation.md).
- **Native generation TST-312 Passed after the CHG-030 correction**, CHG-031: fixed JSBSim v1.3.3 source, successful helper compile/link/export, final attributed reference JSON generated. Preserve the [earlier failure](test-results/2026-12-12-native-export-build-failed.md). Backend physics/dependencies are unchanged; CHG-032 verifies the CPU float64 numerical cell separately.
- CHG-029 supplies the CPU/CUDA x float32/float64 comparisons (TST-313/334), all Passed in CHG-032–034. Native scope is limited to the exported rotation/table/function/dry-atmosphere/fixed-frame derivative cases. [Workflow, resources and artifact paths](20-cuda-native-verification.md).
- **Full CPU regression Passed: all 214 methods**, CHG-028. Zero failures/errors/skips; unittest duration 12.573 s, runner wall time 15.818 s. [Archived report and log](test-results/2026-12-12-generic-backend-214-tests.md). This covers the previous 190 methods and all 24 contact methods together, including shared exports/assembly and the corrected TST-325 fixture.
- CHG-026 adds BKE-027–029 translating-plane geometry, compliant point/skid contact and strict runtime assembly. The earlier targeted 24-method CPU pass is recorded under CHG-027. [Archived report and log](test-results/2026-12-12-contact-24-tests.md). CHG-028 confirms full regression on the identical recorded source digest.
- The user executed the full CPU runner: **190 methods, 189 passed, one fixture error; overall Failed** (CHG-024). [Complete evidence](test-results/2026-12-12-generic-backend-190-tests-failed.md).
- The user then executed the targeted TST-325 rerun: **all eight methods Passed on CPU**, including the corrected overflow fixture (CHG-025). unittest duration 1.667 s; runner wall time 5.134 s. [Report and log](test-results/2026-12-12-sampled-simulation-8-tests.md). No backend code or tolerance was changed and the assistant did not rerun verification.
- Current recorded environment (CHG-028): CPU, Python 3.10.12, Torch 2.14.1+cu130, eight Torch threads; unittest duration 12.573 s. CUDA build metadata does not establish CUDA execution.
- CHG-023 supplies 74 methods for TST-320–328 and reporting runner TST-329. All groups now have individual CPU pass evidence across CHG-024/025 snapshots; this does not make the earlier failed full run a pass.
- CHG-020 records 94 user-executed tests passing in 5.305 s. Device, dependency versions and tested-source digest were not supplied. [Archived evidence](test-results/2026-12-12-generic-backend-94-tests.md).
- CHG-021's 22 methods and the other existing 94 all passed in the CHG-024 CPU run. Preserve the earlier records as history, without inferring their unknown environments from the newer report.
- Full discovery contains 214 methods (190 previous + 24 contact), all Passed together on CPU in CHG-028. Earlier failed/targeted runs remain historical evidence and are not rewritten. Commands/resources/artifacts are in [verification contract 18](18-generic-verification.md) and contract 19.
- Other-device acceptance, earlier specialist reviews, and native parity for additional modules remain separate. Native generation, the four declared comparison cells, isolated-package TST-109, benchmark TST-310, and full CPU/RTX-3060 module regression have separate pass evidence.

## Generic backend matrix

| Requirements | Implementation scope | Implementation state | Verification state |
| --- | --- | --- | --- |
| NUM-001–008/010, BKE-013/014 | Units, rotations, 1D/2D tables, rigid-body dynamics, mass, atmosphere, coefficients, prescribed-speed propeller, controls, expressions and RK4 runtime. | Code written; active subsets documented in contract 13. | Declared CPU regression passed, CHG-024; sampled overflow coverage passed, CHG-025. Complete requirement sets are not accepted. |
| BKE-015 | Explicit atmosphere profile, offline native generator and comparator. | Code written; exporter unit-conversion access fix, CHG-030. | Profile/format tests Passed on CPU/CUDA, CHG-028/031. Native generation Passed, CHG-031; all four declared CPU/CUDA float32/float64 native cells Passed 12/12 metrics, CHG-032–034. |
| BKE-016–018 | Named continuous composition, actuator bank, point loads and thrust arrays. | Code written. | Declared CPU regression passed, CHG-024; sampled overflow fixture is separately tracked. |
| BKE-019 | 3D lookup and strict layered XML, including different grids. | Code and 22 test methods written. | TST-318/319: 22 passed on CPU, CHG-024. |
| BKE-020 | CounterRandom identity/counter/stream/episode streams using Philox4x32-10. | Code written, CHG-022. | TST-320: 8 passed on CPU, CHG-024. |
| BKE-021 | Steady/shear/cosine wind, OU memory and environment sampling. | Code written, CHG-022. | TST-321: 7 passed on CPU, CHG-024. |
| BKE-022 | Rotational point inflow, Mach and normalized rates. | Code written, CHG-022. | TST-322: 6 passed on CPU, CHG-024. |
| BKE-023 | Dynamic fixed-axis propeller, torque envelope and carrier inertia. | Code written, CHG-022. | TST-323: 8 passed on CPU, CHG-024. |
| BKE-024 | Sampled scheduling, state-space/PID/delay and nonlinear helpers. | Code written, CHG-022. | TST-324: 10 passed on CPU, CHG-024; TST-325: all 8 passed on CPU after fixture correction, CHG-025. Declared coverage passed; broader acceptance remains separate. |
| BKE-025 | Strict SI assembly, signal validation, reset-boundary parameters and combined checkpoints. | Code written, CHG-022. | TST-326/327: 19 passed on CPU, CHG-024. |
| BKE-026 | Euler initialization and attributed offline state/trim ingestion. | Code written, CHG-022. Native solving/conversion exporter not implemented. | TST-328: 8 passed on CPU, CHG-024; no trim-convergence claim. |
| BKE-027 | Batched signed planes with constant material/geometry translation and pure absolute-time queries. | Code written, CHG-026. | TST-330: 6 Passed on CPU, CHG-027. |
| BKE-028 | Unilateral point spring/damper, regularized friction, point kinematics and CG wrench transfer. | Code written, CHG-026; explicit penalty subset, no wheel/static-constraint solver. | TST-331: 9 Passed on CPU, CHG-027. |
| BKE-029 | Strict contact assembly, current CG/stage time, existing fault/reset/checkpoint lifecycle. | Code written, CHG-026. | TST-332: 9 Passed on CPU, CHG-027; full shared-package CPU regression Passed, CHG-028. |
| BKE-030 | Capacity/reserve, held actual flow, shortage and bounded cold refill for independent reservoirs. | Code written, CHG-035; no automatic routing/engine law. | TST-335: 8 Passed on CPU/CUDA, CHG-036/037. |
| BKE-031 | Dry-plus-fuel mass/CG/inertia and rates, co-moving momentum flux and moving-CG-label kinematics. | Code written, CHG-035; fixed distribution/location/specific inertia. | TST-336: 7 Passed on CPU/CUDA, CHG-036/037. |
| BKE-032 | Common fuel/rate state, stage mass provider, transactional lifecycle, readouts and strict fuel assembly. | Code written, CHG-035. | TST-337/338: 16 Passed plus full 245-method regression on CPU/CUDA, CHG-036/037; post-fuel native regression pending. |

Before CHG-035, 214 methods Passed on CPU in CHG-028 and CUDA/RTX 3060 in CHG-031. CHG-036/037 and CHG-044 establish all 245 methods passing together on CPU and the recorded CUDA device, including the 31 fuel methods. CHG-044 passed the post-fuel constant-mass native regression. Native fuel agreement remains a separate acceptance item.

## Later scope

Complete wheel/static-friction constraints, mesh/body collisions, slosh/fill-level geometry/arbitrary internal mass transfer/in-flight refueling/exhaust-relative momentum, global Earth coordinates/rotation, complete engine/FCS/XML coverage, Dryden/von Karman turbulence, rotor interference, compile and multi-GPU remain subsequent work. Aircraft-specific assets, task environments and the rsl-rl adapter are outside this backend increment.

Manual reviews TST-223/224 cover this ledger and implementation/verification contracts. Requirement/test links remain in [test.md](test.md); rationale and sources are in [changes.md](changes.md). The complete declared 214-method suite Passed on CPU and the recorded CUDA device, CHG-028/031. Native numerical, other-device, isolated or performance acceptance is not inferred. TST-329 failure reporting, selected success and full-suite CPU/CUDA artifacts are evidenced; other branches remain pending.

TST-225 covers CHG-026 contact scope, reference/reuse choices and script documentation, Pending user review. TST-329's contact selection and full-suite discovery/reporting are evidenced by CHG-027/028. Full shared-package CPU regression Passed; other runner/device branches remain pending. Earlier reports apply to their earlier runner/source snapshots. The assistant did not run verification.

## CUDA/native verification stage

| Acceptance | Scope | Current state |
| --- | --- | --- |
| TST-333 | Full current 245-method suite on cuda:0, strict no-fallback reporting | Passed: all 245 methods on NVIDIA GeForce RTX 3060, CHG-037; historical 214-method run retained, CHG-031 |
| TST-312 | Build/export fixed JSBSim v1.3.3 modules into attributed data | Passed after CHG-030 correction: successful helper build/export and final attributed reference JSON, CHG-031 |
| TST-313/334 CPU float64 | 12 native metrics on CPU | Passed: all 12, zero failed/nonfinite elements, CHG-032 |
| TST-313/334 CUDA float64 | Same 12 native metrics/reference on CUDA | Passed: all 12 on NVIDIA GeForce RTX 3060, zero failed/nonfinite elements, CHG-033 |
| TST-334 CPU float32 | Same reference, float32 tolerances | Passed: all 12, zero failed/nonfinite elements, CHG-034 |
| TST-334 CUDA float32 | Same reference, float32 tolerances | Passed: all 12 on NVIDIA GeForce RTX 3060, zero failed/nonfinite elements, CHG-034 |

TST-226 reviews the staged workflow and its limits, Pending user review. User execution establishes full CUDA module regression, corrected native generation with GNU 11.4.0 and CPU/CUDA float32/float64 agreement for the exported native subset. All planned execution cells of this stage Passed. Later-module/native, isolated installation, performance and manual acceptance remain separate. The assistant only read/copied artifacts and updated records.

The native table cells retain CHG-031–034 source snapshots. CHG-036/037 verify CHG-035's changed shared code and selectors with full CPU/CUDA success. CHG-044 adds a Passed post-fuel constant-mass native regression using the same reference. TST-227 manual review remains pending. CHG-037 also records the user's requested English commit scope.
