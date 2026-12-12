# Backend verification

User-run checks for implemented generic physics, model construction and runtime contracts. Use standard-library unittest and the existing Torch dependency. Run commands from the repository root. Implementation/proof status is maintained in [the ledger](../../../requirements/implementation-status.md), not this guide.

For staged full CUDA regression followed by native reference generation and CPU/CUDA float32/float64 comparisons, use [workflow 20](../../../requirements/20-cuda-native-verification.md). It reuses the tools below and records prerequisites, resources, separate output files and acceptance boundaries. Traceability: BKE-002/005/015, TST-226/312/313/329/333/334, CHG-029.

## Full regression with reports

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py
```

The default is CPU and full discovery. It expects 245 test methods and writes tests.log plus summary.json to outputs/backend-tests/verify-all-cpu. The summary captures actual environment/device, per-test failures and source hashes. A reused output directory replaces those two files; use --output-dir for separate records.

Only the sixteen generic-extension modules (129 methods):

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --suite generic
```

Selected modules, or explicit CUDA:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --module wind shaft
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --device cuda:0
```

CPU is selected unless --device explicitly requests CUDA. No GPU fallback or automatic skip occurs. Zero tests, incomplete execution, failures/errors/skips/expected failures, or source changes during a run cannot produce a passing report. Exit codes: 0 passed, 1 failed, 2 infrastructure error, 130 interrupted. A report is evidence only for its recorded source/environment and tested subset.

## Generic modules

| Test | Module selector / file | Main scope |
| --- | --- | --- |
| TST-320 | random_streams / test_random_streams.py | Philox known answers, unsigned oracle, stream/episode/identity isolation and broad moments. |
| TST-321 | wind / test_wind.py | Steady/shear/cosine profiles and analytical OU behavior. |
| TST-322 | auxiliary / test_auxiliary.py | Rotational point flow, frames, Mach, rates and pure environment reads. |
| TST-323 | shaft / test_shaft.py | Carrier inertia, load/reaction, momentum/work and spin signs. |
| TST-324 | systems / test_systems.py | State-space ZOH/bilinear, PID, delay, deadband and hysteresis. |
| TST-325 | sampled_simulation / test_sampled_simulation.py | Period/phase/hold, rollback, reset and replay. |
| TST-326 | parameters / test_parameters.py | Candidate validation, reset boundary, live references and transactions. |
| TST-327 | model_assembly / test_model_assembly.py | All component factories, functions, checkpoints, episodes and strict configuration. |
| TST-328 | initialization / test_initialization.py | Complete named memory, source records, units/frames and model matching. |
| TST-330 | terrain / test_terrain.py | Signed planes, slope, translating surfaces and query validity. |
| TST-331 | contact / test_contact.py | Point spring/damper/friction forces, CG/frame transfer and numeric diagnostics. |
| TST-332 | contact_simulation / test_contact_simulation.py | Support, analytical/impact refinement, moving platform, assembly and lifecycle. |
| TST-335 | fuel / test_fuel.py | Capacity/reserve, actual demand limits, shortage and cold refill. |
| TST-336 | dynamic_mass / test_dynamic_mass.py | Mass/CG/inertia/rates and co-moving open-system momentum. |
| TST-337 | fuel_simulation / test_fuel_simulation.py | Analytical variable-mass response, depletion, rollback/reset/replay and readers. |
| TST-338 | fuel_assembly / test_fuel_assembly.py | Dry/gross convention, current-CG loads, signals, initial states and strict schema. |

Fuel-only checks (31 methods) and shared full regression (245 methods):

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --module fuel dynamic_mass fuel_simulation fuel_assembly --output-dir outputs/backend-tests/fuel-cpu
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --output-dir outputs/backend-tests/fuel-regression-cpu
```

Both write tests.log/summary.json in their named directories. Purpose, co-moving fuel assumptions, independent expectations and resource estimates are in [contract 21](../../../requirements/21-fuel-and-variable-mass.md), BKE-030–032/TST-227/335–338/CHG-035. CUDA full regression uses --device cuda:0 and a separate output directory, as documented there.

Contact-only checks (24 methods), with a separate artifact directory:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --module terrain contact contact_simulation --output-dir outputs/backend-tests/contact-cpu
```

This writes tests.log and summary.json under outputs/backend-tests/contact-cpu. Contact includes an explicit penalty model; select a physics step that resolves its stiffness and friction scales. Expected values, limits and resource estimates are in [contract 19](../../../requirements/19-generic-ground-contact.md).

Existing test_units, test_rotations, test_tables, test_mass, test_atmosphere, test_expressions, test_controls, test_aerodynamics_propeller, test_simulation, test_atmosphere_profiles, test_reference_validation, test_composition, test_actuator_bank, test_effectors, test_tables_3d and test_expressions_3d are included in full discovery.

Direct unittest commands remain available, without the reporting wrapper:

```sh
uv run --locked --package jsbsim-torch -m unittest discover -s packages/jsbsim_torch/tests -p test_shaft.py -v
uv run --locked --package jsbsim-torch -m unittest discover -s packages/jsbsim_torch/tests -p 'test_*.py' -v
```

For direct discovery, set JSBSIM_TORCH_TEST_DEVICE=cuda:0 explicitly to select CUDA. The wrapper instead sets it from --device. Synthetic tests need no aircraft or native JSBSim checkout. Source attribution, exact method counts, tolerances and acceptance limits are in [verification contract 18](../../../requirements/18-generic-verification.md).

## Resources and interpretation

Unmeasured estimates: seconds to a few minutes on CPU, approximately 1 GB process RAM depending on Torch, and 1–3 GB CUDA context/libraries if selected. Scenarios use small batches and a few hundred substeps; distribution checks use 4096 identities. Wall time is test duration, not throughput. Actual versions/resources are recorded by the wrapper.

Float64 algebra generally uses 1e-10 absolute/relative tolerance; coupled integrations use 2e-9–3e-9 absolute. Float32 checks generally use 2e-6–3e-6, with table-specific exceptions in the scripts. Random integer/oracle conversion is exact in float64; statistical bounds are broad sanity checks, not RNG certification. See contract 18 for expected-value rationale. Retain the complete log on failure.

## Separate optional acceptance

Isolated backend installation (TST-109) may download/install another compatible Torch build and consume GB of disk/cache. It is separate from the normal workspace workflow:

```sh
uv run --isolated --no-project --with ./packages/jsbsim_torch -m unittest discover -s packages/jsbsim_torch/tests -p 'test_*.py' -v
```

Benchmark TST-310 is not part of discovery. It measures the no-external-force rigid-body case, not a complete aircraft or training workflow:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/benchmark.py --device cpu --num-envs 256 --physics-steps 200 --output outputs/backend-tests/benchmark-cpu.json
```

Native module generation/comparison (TST-312/313) requires a separate choice. Generation needs local baseline source, CMake >=3.18 and a C++17 compiler; default two jobs, estimated minutes to tens of minutes. Reading existing JSON does not require compiling:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/export_reference.py --source thirdparty/jsbsim --jobs 2 --output outputs/native-reference/jsbsim-1.3.3.json
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cpu --dtype float64 --output outputs/native-reference/comparison-cpu-f64.json
```

Run the comparator only after valid native data exists. These commands are not invoked by verify_generic.py. See [native reference contract](../../../requirements/14-native-module-reference.md) for scope, provenance, tolerances and output policy. Unit tests of format handling do not replace native numerical evidence.

Traceability: CHG-023/026/035, TST-224/225/227/301–338 applicable subsets, BKE-013–032, VAL-001/003/009/011.
