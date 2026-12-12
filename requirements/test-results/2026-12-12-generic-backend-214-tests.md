# Generic backend verification: 214 tests passed

Recorded on 2026-12-12 (Asia/Shanghai), CHG-028. The user executed full CPU discovery after the contact increment. The assistant inspected and archived existing reports without running project logic.

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --output-dir outputs/backend-tests/contact-regression-cpu
```

Result: **214 methods Passed on CPU**, with zero failures, errors, skips, expected failures or unexpected successes. The verbose log contains 214 individual ok results. unittest duration: 12.573 s; runner wall time: 15.818351377994986 s. These are verification durations, not throughput benchmarks.

| Artifact | Original location / SHA-256 |
| --- | --- |
| [Structured report](2026-12-12-generic-backend-214-tests.json) | outputs/backend-tests/contact-regression-cpu/summary.json; bfda93b651869ed0d578d7b6fe00c2cdcaed47a3b0ba0d61f6a8151ca4c73be1. |
| [Runner log](2026-12-12-generic-backend-214-tests.log) | outputs/backend-tests/contact-regression-cpu/tests.log; eafa46cf18794a18a2768859f53de3a1804a6ca4967ef487a568cb44138b2a06. |

Environment: CPU, Python 3.10.12, Torch 2.14.1+cu130, backend 1.3.3, Linux x86_64, eight Torch threads. CUDA build 13.0 is package metadata and does not establish CUDA execution. Peak process RSS: 598650880 bytes. Recorded timestamps: 2026-12-12T08:25:21.149394+00:00 to 08:25:36.969971+00:00 (16:25 Asia/Shanghai).

The runner records sources_unchanged=true and source-set SHA-256 `baf6e511c98d714b1b28c87c4e5019f77912555b1248cb7f4b5a731dd9324430`, identical to the [24-method contact run](2026-12-12-contact-24-tests.md). The full run therefore verifies all discovered groups together on that same recorded source set. No code, script, configuration or dependency changed during this archival update.

| Coverage group | Passed methods |
| --- | --- |
| Earlier core/composition/native-format/3D-table methods, TST-301–309/311/314–319 | 116 |
| Random/wind/flow/shaft/systems/sampled-runtime/parameters/assembly/initialization, TST-320–328 | 74 |
| Plane/contact/runtime integration, TST-330–332 | 24 |
| Total | 214 |

The corrected TST-325 overflow fixture, old regressions, shared exports/assembly and contact scenarios all passed in this complete run. TST-329 now has evidence for successful full discovery and artifact recording, alongside earlier failure/selected-run evidence. This does not test every runner infrastructure/error branch.

The complete CPU unit/module regression gap is closed for this snapshot. Preserve earlier failed and targeted records as historical evidence. Native generation/comparison TST-312/313, isolated installation TST-109, performance TST-310, CUDA/cross-device acceptance, training, complete JSBSim compatibility and manual reviews remain separate; they are not accepted by these unit tests.

Traceability: implemented BKE-013–029 and NUM/FDM/SIM subsets in contracts 13–19, SCP-006/008–011/017/020, VAL-001/003/009/011; TST-003/004/224/225/301–309/311/314–332. TST-329 is reporting evidence rather than an additional counted method. Full requirement acceptance remains bounded by the declared subsets in [implementation-status.md](../implementation-status.md).
