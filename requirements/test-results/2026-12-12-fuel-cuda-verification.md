# Fuel increment: complete CUDA regression passed

Recorded on 2026-12-12 (Asia/Shanghai), CHG-037. The user reported CUDA regression completion and requested an English commit. The assistant inspected and archived existing artifacts without running tests or project logic.

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --device cuda:0 --output-dir outputs/backend-tests/fuel-regression-cuda-0
```

**Passed: 245/245 methods**, zero failures/errors/skips/expected failures/unexpected successes. The verbose log contains 245 individual ok results. unittest duration: 38.018 s; runner wall time: 42.00923377698928 s. Device cuda:0 / NVIDIA GeForce RTX 3060; Python 3.10.12, Torch 2.14.1+cu130, backend 1.3.3, Linux x86_64, eight Torch threads.

| Artifact | Original source / SHA-256 |
| --- | --- |
| [Structured report](2026-12-12-generic-backend-245-tests-cuda.json) | outputs/backend-tests/fuel-regression-cuda-0/summary.json; b6c695293d3f851c32aef345f7e498828097012fd3f7772939790db52ac981d0 |
| [Verbose log](2026-12-12-generic-backend-245-tests-cuda.log) | outputs/backend-tests/fuel-regression-cuda-0/tests.log; 97733c7a45dd2b06f719d580af10d4728d3d1b7c4bbc84ac5cb595421385418f |

Timestamp: 2026-12-12T10:29:21.341338+00:00 to 10:30:03.353650+00:00 (18:29–18:30 Asia/Shanghai). Peak process RSS: 1596829696 bytes; peak Torch CUDA allocation: 11822592 bytes. The allocation metric is not total GPU context memory. Durations are verification records, not performance acceptance.

The runner records sources_unchanged=true and source-set digest `98ad327a932ba47aafb9abd1cb336b7a68a92866c5a42a8f5c56c4365250cc45`, matching the [31/245 CPU runs](2026-12-12-fuel-cpu-verification.md). Before commit preparation, static sha256sum checks against the report's file manifest confirmed that all recorded backend/test/project/example files still match their tested contents. This check reads bytes only and does not execute project code.

The complete declared suite, including all 31 fuel/mass methods (TST-335–338) and the previous 214 methods, now has CPU and recorded-GPU pass evidence for the same snapshot. TST-329 CUDA reporting and TST-333 full current-device regression are evidenced. BKE-030–032 acceptance is limited to the fixed-distribution/co-moving-removal subset documented in contract 21.

Post-fuel shared constant-mass native comparison TST-313/334 remains Pending user execution. The earlier four-cell native pass identifies the pre-fuel backend source snapshot and is preserved unchanged. Native fuel parity, complete FDM-010, additional hardware, isolated installation, benchmarks, aircraft/training and manual reviews remain separate. No implementation, dependency, tolerance or test count changed during archival/commit preparation; tests are not rerun by the assistant.

Traceability: BKE-013–032 and implemented NUM/FDM/SIM subsets, SCP-006/008–011/017–020, VAL-001/003/009/011; TST-003/004/216/217/227/329/333/335–338 and counted method groups. The requested commit is scoped to the tested jsbsim_torch increment and related requirements/evidence, preserving unrelated untracked jsblab files.
