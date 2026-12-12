# Sampled simulation verification: eight tests passed

Recorded on 2026-12-12 (Asia/Shanghai), CHG-025. The user executed the targeted reporting runner after the CHG-024 fixture correction. The assistant read and archived the existing artifacts without executing project logic.

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --module sampled_simulation
```

Result: **8 methods passed, zero failures/errors/skips/expected failures/unexpected successes.** unittest duration: 1.667 s; runner wall time: 5.133875351006282 s. These are verification durations, not throughput benchmarks.

| Artifact | Source / SHA-256 |
| --- | --- |
| [Structured report](2026-12-12-sampled-simulation-8-tests.json) | outputs/backend-tests/verify-modules-cpu/summary.json; 0f151a520d46da7ff7fefce315c9e8d17f2327ab6ea61cd9376cf302c380a428. |
| [Runner log](2026-12-12-sampled-simulation-8-tests.log) | outputs/backend-tests/verify-modules-cpu/tests.log; 15a98fac42aa60430e4b7e9918d909326bc97416b71cdab2a46098ac21ee9c75. |

Environment: CPU, Python 3.10.12, Torch 2.14.1+cu130, backend 1.3.3, Linux x86_64, eight Torch threads. CUDA build metadata does not establish CUDA execution. Peak RSS: 582893568 bytes. Recorded timestamps: 2026-12-12T07:58:23.497843+00:00 to 07:58:28.633949+00:00 (15:58 Asia/Shanghai).

The runner records sources_unchanged=true and source-set SHA-256 `c310ac0d2ca0fcf7c44058be8e52ed5343af91e72f925dcccc6ff607c63d60eb`. The corrected test file's recorded digest `85bae6f94ce1cdbf62494d9537d705da24556c1d02544a863fe79e1aad0f3f1c` matches the file inspected during archival.

TST-325 is Passed on CPU for the recorded snapshot, including the previously unreachable integrator/control fault and sampled-memory rollback assertions. TST-329 now has evidence for a successful selected-module run as well as the earlier full-run failure reporting. Other runner/device/infrastructure branches remain unverified.

The [earlier full 190-method run](2026-12-12-generic-backend-190-tests-failed.md) remains Failed with 189 individual passes and one fixture error. Together the two runs provide individual pass evidence for all 190 methods across their respective snapshots; a fresh successful full 190-method run has not been supplied. Native comparison, isolated installation, performance and CUDA acceptance remain separate. No backend implementation or test change was made during this archival update.

Traceability: SCP-006/010/011, BKE-024, NUM-007/008, SIM-004/005/007/011, VAL-001/003/009/011, TST-003/004/224/325/329.
