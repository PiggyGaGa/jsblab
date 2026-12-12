# CUDA regression and native reference generation

Recorded on 2026-12-12 (Asia/Shanghai), CHG-031. The user reported finishing the corrected export. Static inspection found its final attributed JSON and successful build/export log, plus the previously generated full CUDA test report. The assistant archived these existing artifacts without executing tests, builds, binaries or comparisons.

## Evidence

| Artifact | Original location / SHA-256 |
| --- | --- |
| [CUDA structured report](2026-12-12-generic-backend-214-tests-cuda.json) | outputs/backend-tests/full-cuda-0/summary.json; 8cce0ce35fd18542d5e74542650584fb2733271790bb3698c1c0381d349b9c03. |
| [CUDA log](2026-12-12-generic-backend-214-tests-cuda.log) | outputs/backend-tests/full-cuda-0/tests.log; 41087e662bde95e635252bde9b90aa095f8e8d908ce918db25e5e1cb42059835. |
| [Generated native reference](2026-12-12-native-reference-generated.json) | outputs/native-reference/jsbsim-1.3.3.json; 096ff4f3ac3e696f945f12657cf044afdc69ca6d1837c614ea1cf7756898e10d. |
| [Successful native build/export log](2026-12-12-native-reference-generated.log) | outputs/native-reference/builds/native-reference-48g9a4lu/build.log; ab80eeb3d1af72e5bd56ec1aa0370eab538f79d3d896d83f0dc7c628e1c6fb96. |

Original commands:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --device cuda:0 --output-dir outputs/backend-tests/full-cuda-0
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/export_reference.py --source thirdparty/jsbsim --jobs 2 --output outputs/native-reference/jsbsim-1.3.3.json
```

## CUDA result — TST-333

**Passed: all 214 methods**, zero failures/errors/skips/expected failures/unexpected successes. The verbose log contains 214 individual ok results. Actual device cuda:0, NVIDIA GeForce RTX 3060; Python 3.10.12, Torch 2.14.1+cu130, CUDA build 13.0, eight Torch threads. unittest duration 32.540 s; runner wall time 36.36632000700047 s. Peak Torch CUDA allocation: 10735104 bytes; peak process RSS: 1682608128 bytes. Torch allocation is not total device memory consumption.

Timestamps: 2026-12-12T08:35:21.671189+00:00 to 08:35:58.040039+00:00 (16:35 Asia/Shanghai). sources_unchanged=true; source-set digest `baf6e511c98d714b1b28c87c4e5019f77912555b1248cb7f4b5a731dd9324430` matches the complete CPU run. This verifies the same 116+74+24 method groups on the recorded GPU, including float32 subcases and float64 checks. It does not establish direct trajectory differences for every CPU/GPU case, hardware portability or throughput acceleration. Non-tensor metadata/parser work remains host work.

## Native generation result — TST-312

**Passed generation after CHG-030 correction.** The log records successful libJSBSim and jsbsim_native_reference compile/link, followed by execution of the exporter. The final attributed JSON was published; earlier protected-member errors remain archived separately.

Recorded baseline: JSBSim v1.3.3, commit `66f7fafc07fe13e7ede9db20873030fed2881713`. Native version `1.3.3 Dec 12 2026 16:41:41`, compiler 11.4.0, Release/two jobs, generated_utc `2026-12-12T08:41:46.745829+00:00` (16:41 Asia/Shanghai). Exact build duration and peak resources were not supplied.

Generator provenance:

- Combined exporter digest: `220a9710ccf2f7cab0ef23adf7f3d5604724434f2998918762ee8ae099d653ba`.
- Source archive: `bf114f5bcd2928f1bdea9d23af8fa8f181f83926e05eb7f54b550763f5d78998`.
- Executable: `dddf4f08929eb93b8e87ac8666b0e4dc13748759856ad90d98edd736f7d279cf`.
- CMake cache: `ab330b0bc528281c04d4232f35494ad616f42241642d83921e943f310012761c`.
- Static inspection confirmed that the corrected copied export.cpp digest `e5819c624d4f23374e69151002170990061d7b37f7fffd47067ed8d7d1f7b571` matches the current helper. Its provenance is separate from the CUDA runner's Python source-set record.

These records establish generation, not native numerical agreement. Strict complete schema validation and the 12 numerical metrics are exercised by the next comparator command.

## Next step — TST-313/334 CPU float64

```sh
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cpu --dtype float64 --output outputs/native-reference/comparison-cpu-f64.json
```

The user runs it. Estimated seconds to tens of seconds, around 1 GB host RAM including Torch; no GPU, network or native rebuild. Accept exit zero, passed=true, all 12 metrics passing with the recorded reference digest and explicit CPU float64. Preserve full errors/indices on failure; do not widen tolerances. After CPU float64 passes, continue CUDA float64 then CPU/CUDA float32 using [workflow 20](../20-cuda-native-verification.md).

At archival, all four TST-313/334 matrix cells remain Pending user execution. Native scope is limited to rotations, 1D/2D tables, the exported function, dry standard atmosphere and instantaneous zero-planet-rate/no-contact rigid-body derivatives. No aircraft, full upstream compatibility, ground-contact native equivalence, performance or training acceptance is inferred. No code or dependency changed during archival.

Traceability: BKE-002/005/015 and implemented BKE-013–029 subsets, NUM/FDM/SIM subsets in contracts 13–20, SCP-002/006/008–011/017/020, VAL-001/002/003/009/011; TST-003/004/226/312/313/329/333/334 and the 214 module methods.
