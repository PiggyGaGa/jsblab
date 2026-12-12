# Generic backend verification scripts

CHG-023 delivers the scripts previously deferred under CHG-022. The user requested verification scripts, not assistant execution. No tests, imports, simulations, type checks, native builds or benchmarks were run by the assistant. Actual status belongs in [implementation-status.md](implementation-status.md).

Scope: BKE-020–026 in [contract 17](17-generic-runtime-and-models.md), BKE-027–029 point contact in [contract 19](19-generic-ground-contact.md) and BKE-030–032 co-moving fuel/mass in [contract 21](21-fuel-and-variable-mass.md), plus existing generic regression. Complete wheel constraints, arbitrary mass transfer/slosh/exhaust, global Earth, complete engines/XML and advanced turbulence remain outside these scripts. Traceability: SCP-006/008–011, NUM-002–008, declared FDM/SIM subsets, VAL-001/003/009/011, TST-224/225/227/320–338, CHG-023/026/035.

## Module coverage

| Test | Script under packages/jsbsim_torch/tests | Methods | Acceptance scope |
| --- | --- | --- | --- |
| TST-320 | test_random_streams.py | 8 | Published Philox zero vector, independent scalar unsigned oracle for high words/multiple blocks, identity/reorder/batch/width invariance, stream/episode isolation, ownership, open interval, broad moments and invalid inputs. |
| TST-321 | test_wind.py | 7 | Hand-computed steady/shear wind, cosine timing, OU identity/decay/innovation/ensemble moments, row diagnostics and float32. |
| TST-322 | test_auxiliary.py | 6 | Hand-computed rotational point flow and rotated wind, datum invariance, normalized rates, sea-level Mach, pure sampling and local wind. |
| TST-323 | test_shaft.py | 8 | Torque envelope, known thrust/load/reaction, gyro sign, carrier conversion, integrated arbitrary-axis/spin momentum/work, opposite rotors, envelope and float32. |
| TST-324 | test_systems.py | 10 | Known state-space derivatives/feedthrough, analytical first/second-order ZOH, independently derived bilinear coefficients, PID/anti-windup/derivative memory, delay, deadband/hysteresis and invalid configuration. |
| TST-325 | test_sampled_simulation.py | 8 | Piecewise held-force trajectory, period/phase, pre-update reads, sampled/continuous/integrator/control fault rollback, reset/replay, schedule identity and float32. |
| TST-326 | test_parameters.py | 6 | Live views, coupled-candidate checks, atomic rejection, reset/fault boundaries, row indices, snapshot load and ownership. |
| TST-327 | test_model_assembly.py | 13 | Analytical actuator/load/mass integration, all eight factories, function bindings/live scalar parameters, OU phase timing, pure refresh, episode reset/replay, combined checkpoint transactions, independent instances, strict schemas, JSON example and float32. |
| TST-328 | test_initialization.py | 8 | Shared/per-row records, digest/provenance, known Euler attitude, complete memory, wrong frames/identity/metadata, nonfinite/degenerate state, duplicate JSON and matching assembled initial-file ingestion. |
| TST-330 | test_terrain.py | 6 | Signed normal distances, sloped/translating planes, independent clocks, ownership, nonfinite query isolation and float32. |
| TST-331 | test_contact.py | 9 | Analytical normal/friction loads, dissipation/bound, rotational flow, moving ground, frame/datum transforms, ownership, invalid rows/parameters and batch agreement. |
| TST-332 | test_contact_simulation.py | 9 | Static/analytical support, drop energy/refinement, stage-time platform, ballistic separation, reset/replay, current CG, overflow quarantine and strict configuration identity. |
| TST-335 | test_fuel.py | 8 | Capacity/reserve, bounded rate/shortage, cold refill conservation, roundoff, ownership, invalid domains and dtype/batch. |
| TST-336 | test_dynamic_mass.py | 7 | Analytical gross properties/rates, intrinsic inertia, finite differences, open-system momentum flux, CG-label kinematics, no-flow reduction and diagnostics. |
| TST-337 | test_fuel_simulation.py | 9 | Free-datum/logarithmic force/torque analytics, depletion, demand clock, transactional rollback/reset/checkpoint and owned readers. |
| TST-338 | test_fuel_assembly.py | 7 | Dry/gross/current-CG load semantics, per-row fuel, velocity readouts, mass/fuel/functions, initial overrides, identity/schema and float32 batch. |
| TST-329 | tools/verify_generic.py | User-run tool | Real test execution, strict nonzero discovery/completion, failure status, device selection, logs, environment/source provenance and JSON summary. No separate unittest method is counted for this tool. |
| TST-224 | Documentation/manual review | Not executable | Coverage, independent expected values, tolerances, resources, honest status, source attribution and report interpretation. |

CHG-023 delivered 74 extension methods, CHG-026 added 24 contact methods, and CHG-035 adds 31 fuel/mass methods: **129 extension methods in sixteen files**, plus 116 earlier methods, **245 expected for full discovery**. Counts are static, not execution evidence. Tests use standard-library unittest and existing Torch; no dependency or third-party checkout is added. Fixtures contain no aircraft parameters. Contract 19/TST-225 covers contact, and contract 21/TST-227 covers fuel assumptions, independent expectations, tolerances/resources and targeted/full-regression commands.

## User commands

Run from the repository root. Recommended full regression, once:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py
```

Only the new modules, when a smaller run is preferred:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --suite generic
```

Select modules, for example wind and propulsion:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --module wind shaft
```

CUDA is opt-in, without fallback or skipping:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --device cuda:0
```

An individual file can also run through existing unittest discovery:

```sh
uv run --locked --package jsbsim-torch -m unittest discover -s packages/jsbsim_torch/tests -p test_random_streams.py -v
```

Direct discovery defaults to CPU unless JSBSIM_TORCH_TEST_DEVICE is supplied. The reporting runner sets it from --device, default CPU. --module accepts random_streams, wind, auxiliary, shaft, systems, sampled_simulation, parameters, model_assembly, initialization, terrain, contact, contact_simulation, fuel, dynamic_mass, fuel_simulation and fuel_assembly. It overrides suite selection, rejects duplicate modules and does not run selected modules twice.

## Artifacts and acceptance

Default directories are outputs/backend-tests/verify-all-cpu, verify-generic-cpu, verify-modules-cpu, or the corresponding CUDA suffix. --output-dir selects another location. Reusing a directory replaces its tests.log and summary.json; choose a new directory to retain separate runs. These generated outputs stay outside source control.

tests.log contains verbose unittest output, tracebacks and captured test stdout/stderr. summary.json records:

- Actual Python executable/version, platform, Torch/package versions, Torch thread count, requested/actual device and CUDA details only when selected.
- Selected/discovered test IDs, executed count, failed/error/skipped/expected-failure/unexpected-success IDs, timestamps and wall time.
- SHA-256 records for backend/test Python sources, the runner, project/lock metadata and the JSON example. Source changes during a run invalidate the provenance and return an infrastructure error.
- Process peak RSS when available and CUDA peak allocation when CUDA was explicitly selected. Wall time is verification duration, not a simulation throughput benchmark.

Success requires positive discovery, all discovered tests completed, no failures/errors/skips/expected failures, and unchanged source records. Exit codes: 0 passed, 1 failed acceptance, 2 infrastructure error, 130 interrupted. A successful report does not establish native JSBSim equivalence, hardware portability or performance acceptance.

Estimated, unmeasured resources: small batches and at most a few hundred physical substeps per scenario; random moment checks use 4096 identities and tens of thousands of samples. Expect seconds to a few minutes on CPU, around 1 GB process RAM depending on Torch, and approximately 1–3 GB CUDA context/libraries when selected. Real usage is environment-dependent; estimates are not acceptance thresholds. No network, native compiler, training or benchmark is invoked by the runner.

## Independent expectations and tolerances

- Algebraic float64 checks generally use 1e-10 absolute/relative tolerance. Coupled RK4 checks use 2e-9 or 3e-9 absolute tolerance. Float32 physical checks use approximately 2e-6–3e-6; individual scripts state exceptions.
- Philox bit conversion/oracle checks use exact float64 equality. The external known-answer source is [Random123 v1.14.0 kat_vectors](https://github.com/DEShawResearch/random123/blob/v1.14.0/tests/kat_vectors), philox4x32 ten-round all-zero counter/key. It is a data reference, not an installation dependency. The scalar oracle uses Python wide-integer multiplication rather than the backend's tensor limb arithmetic.
- Statistical checks have fixed inputs and broad multi-sigma sanity bounds. They check uniform/normal and OU moments, not full RNG quality certification or a native turbulence model.
- Rotor scenarios have zero aerodynamic loads, zero gravity and analytical torque/work identities; arbitrary-axis and opposite-spin cases expose sign/double-inertia errors without aircraft data.
- Integration step sizes are chosen to resolve the fastest tested lag. Failure should retain the full report/log; tolerances must not be widened merely to obtain a pass.

Native TST-312/313, isolated TST-109 and benchmark TST-310 remain separate commands in the existing [test guide](../packages/jsbsim_torch/tests/README.md) and [native contract](14-native-module-reference.md). Current execution evidence and any correction/rerun status belong in [implementation-status.md](implementation-status.md) and [test.md](test.md).
