# CUDA and native-reference verification workflow

CHG-029 starts the next user-executed verification stage after the complete 214-method CPU pass. Reuse the existing reporting runner, native exporter and comparator. No physical code, test script, dependency, installation policy or tolerance changes are needed for this workflow. Current results belong in [implementation-status.md](implementation-status.md), with original evidence retained under test-results.

CHG-030 corrects the offline exporter's two protected-unit-constant accesses using the exact local 0.3048 factor. The original stage-B command below creates a fresh build with corrected helper provenance. Keep the old failed directory unchanged; see [failure diagnosis and rerun resources](test-results/2026-12-12-native-export-build-failed.md), TST-226/312/313/334. Actual correction status remains in the separate ledger.

CHG-035 adds fuel/mass scripts and changes shared mass/runtime code. Current full discovery is 245 methods; use the fresh output directories in [contract 21](21-fuel-and-variable-mass.md) for revision-specific CPU/CUDA regression. The earlier 214-method and four native-matrix passes remain evidence for their recorded previous source snapshot. Rerun the existing native comparisons for shared constant-mass regression with fresh report output names; those native cases do not cover fuel physics. Traceability: BKE-030–032, TST-227/335–338 and TST-313/333/334.

Traceability: SCP-002/006/008–011/017/020, BKE-002/005/015, NUM-001–008/010, implemented FDM/SIM subsets, VAL-001/002/003/009/011; TST-226/312/313/329/333/334. TST-226 is manual workflow review, TST-333 is full CUDA regression, and TST-334 is the native device/precision matrix. These acceptance items reuse existing tools and add no unittest methods.

## Execution ownership and prerequisites

The user runs all commands below. The assistant performs static preparation and later reads/archives the generated evidence unless the user separately authorizes execution. Starting this workflow does not itself establish any CUDA or native pass.

Use the repository root and the existing uv workspace. Do not change Torch, uv.lock, drivers or the third-party checkout as a preparation step. The installed Torch build must support the available NVIDIA device/driver; the CUDA runner checks availability and fails without CPU fallback. The recorded CPU Torch build suffix does not prove that a GPU can execute. A missing standalone nvcc is not by itself a blocker for these eager Torch tests; no custom CUDA compilation is part of this stage.

Native generation needs Git, CMake >=3.18, and a working C/C++17 toolchain. Static preparation found command paths for cmake and c++ and confirmed that local v1.3.3 resolves to `66f7fafc07fe13e7ede9db20873030fed2881713`. Tool versions, compilation/linking and GPU runtime readiness were not executed or established. No existing outputs/native-reference directory was present at preparation time.

Each command is a separate stage. Record its exit status and output. Stop the dependent native sequence if export or CPU float64 comparison fails; retain its report/build.log. CUDA tests and native generation are independent, so a CUDA failure does not prevent CPU native-reference work. Do not interpret an old output file as success from a newly failed command. Output names below are distinct from the archived CPU unit-run directory; rerunning the same command replaces that named report.

## A. Full CUDA module regression — TST-333

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --device cuda:0 --output-dir outputs/backend-tests/full-cuda-0
```

Purpose: run all 245 current methods with the explicit CUDA test device, exercising float64 checks and float32 subcases. The original CHG-029 stage contained 214 methods. This is device execution against existing expectations, not a performance benchmark or a complete direct CPU/CUDA trajectory-difference comparison. Non-tensor schema/metadata cases remain host work.

Outputs: outputs/backend-tests/full-cuda-0/tests.log and summary.json. The report records requested/actual device, GPU name, Torch/CUDA metadata, source hashes, test IDs/results, duration, peak process RSS and CUDA peak allocated bytes. Availability failure produces an infrastructure-error report and nonzero exit, with no implicit fallback.

Acceptance for CHG-035: exactly 245 methods discovered/completed, no failures/errors/skips/expected failures/unexpected successes, status passed, sources_unchanged=true and actual device cuda:0. Existing tolerances are unchanged. Any source revision changing discovery requires an explicit count update before interpreting its run. Historical 214-method evidence is not rewritten.

Unmeasured estimate: seconds to several minutes; around 1 GB host process RAM and approximately 1–3 GB GPU context/libraries plus test allocations. Small-batch double-precision tests can be slower on a GPU than on CPU; duration alone is not an acceptance failure or a throughput result.

## B. Generate the native baseline once — TST-312

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/export_reference.py --source thirdparty/jsbsim --jobs 2 --output outputs/native-reference/jsbsim-1.3.3.json
```

Purpose: archive the fixed official baseline commit into a fresh separate directory, build its C++ library and the existing module exporter, then run that exporter. No aircraft is loaded, no native Python binding is installed, and the checkout/HEAD is not switched. Uncommitted third-party files are excluded by git archive. The generator does not use Torch to produce expected values.

Outputs: outputs/native-reference/jsbsim-1.3.3.json and a freshly printed outputs/native-reference/builds/native-reference-*/build.log. Retain the build directory, source archive, CMake cache, executable, raw data and final attributed JSON. Generation records baseline/compiler/version, source/exporter/executable digests, timestamp and build-log location. Publication of the final JSON is atomic; a failed generation can leave a previous successful file in place.

Acceptance: command exit zero, the exporter prints its successful output, and the data identify v1.3.3 / `66f7fafc07fe13e7ede9db20873030fed2881713` with actual generator provenance. Generation success is separate from numerical comparison. The comparator subsequently performs strict schema validation.

Unmeasured estimate: minutes to tens of minutes, two parallel build jobs, about 1–3 GB host RAM and hundreds of MB to roughly 1 GB disk. This CPU build/export does not need a GPU or network download. If compilation fails, inspect the printed build.log rather than switching to the checkout's newer HEAD.

## C. Compare on CPU float64 first — TST-313/334

Run only after successful generation:

```sh
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cpu --dtype float64 --output outputs/native-reference/comparison-cpu-f64.json
```

Purpose: establish native agreement independently of GPU effects. The exporter supplies 5 rotations, 7 one-dimensional and 6 two-dimensional table queries, 3 function samples, 13 atmosphere altitudes and 3 rigid-body acceleration cases. The current fixed exporter yields **12 named numerical metrics**.

Outputs: comparison-cpu-f64.json plus terminal PASS/FAIL metrics. Acceptance: exit zero, passed=true, exactly 12 expected metrics with every passed=true, no error, the correct native baseline/scope and actual CPU float64. Retain the reference SHA-256 and native_generator fields; these must identify the exact file produced in stage B. Tolerances are already specified in [contract 14](14-native-module-reference.md), including separate atmosphere tolerances; do not relax them simply to obtain a pass.

Unmeasured estimate: seconds to tens of seconds, around 1 GB host process RAM including Torch, no native rebuild and no GPU requirement.

## D. Compare the same baseline on CUDA float64 — TST-313/334

After stage C passes and CUDA is available:

```sh
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cuda:0 --dtype float64 --output outputs/native-reference/comparison-cuda-0-f64.json
```

Purpose: compare CUDA outputs to the same independent native values. Apply the same 12-metric criteria and reference digest as CPU float64, with actual CUDA device and dtype recorded. Failure is reported rather than silently running CPU.

Unmeasured estimate: seconds to tens of seconds, around 1 GB host RAM and approximately 1–3 GB CUDA context/libraries plus small comparison allocations. No native rebuild occurs.

## E. Complete float32 coverage — TST-334

After the float64 stages pass, run both precision variants against the same generated file:

```sh
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cpu --dtype float32 --output outputs/native-reference/comparison-cpu-f32.json
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cuda:0 --dtype float32 --output outputs/native-reference/comparison-cuda-0-f32.json
```

Each report must independently meet the 12-metric criteria using the existing float32 tolerances. Resources/output interpretation are as in stages C/D. The native file is generated once and reused unchanged; four successful reports are required to accept the full CPU/CUDA x float32/float64 native matrix. Partial results are recorded individually, without accepting an absent device/precision cell.

## Scope and evidence handling

The independent reference covers rotations, 1D/2D tables, one explicit function expression, dry standard atmosphere with profile=jsbsim, and instantaneous rigid-body derivatives with no planet rotation or contacts. It does not establish native parity for 3D tables, complete expression/XML support, wind/turbulence, rotors, sampled controls, ground contact, long trajectories, aircraft, tasks, training or performance. CUDA unit tests cover the declared generic subsets separately, using their existing analytical/format/lifecycle expectations.

Keep the full CUDA summary/log, final native reference JSON, printed native build.log and all comparison JSON files. A CUDA failure should preserve its complete log; a native mismatch should preserve metric errors/indices and the exact input digest. Initial matrix:

| Item | Evidence | Initial status |
| --- | --- | --- |
| TST-333 | CUDA summary/log; original 214 methods, current 245 | See ledger for source-specific results |
| TST-312 | Native generator/build log and attributed data | Pending user execution |
| TST-313/334 CPU float64 | 12-metric comparison report | Pending user execution |
| TST-313/334 CUDA float64 | 12-metric comparison report | Pending user execution |
| TST-334 CPU float32 | 12-metric comparison report | Pending user execution |
| TST-334 CUDA float32 | 12-metric comparison report | Pending user execution |

This table records preparation status, not live progress. Actual results are maintained in the separate implementation ledger and test index. TST-226 manual review does not require another executable script. No assistant verification run, hardware probe, native build, import, simulation or benchmark was performed during CHG-029 preparation.
