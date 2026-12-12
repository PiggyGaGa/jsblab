# Fuel verification and full CPU regression passed

Recorded on 2026-12-12 (Asia/Shanghai), CHG-036. The user reported both requested scripts passing. The assistant inspected and archived the generated reports/logs without executing tests or project logic.

| Run | Result | unittest duration | Runner wall time | Peak process RSS |
| --- | --- | --- | --- | --- |
| Fuel/dynamic mass/runtime/assembly | 31/31 Passed | 3.689 s | 7.307538184992154 s | 585244672 bytes |
| Complete backend CPU regression | 245/245 Passed | 14.711 s | 18.292947861002176 s | 598880256 bytes |

Both report status=passed, zero failures/errors/skips/expected failures/unexpected successes and sources_unchanged=true. The verbose logs contain 31 and 245 individual ok results. Both use source-set SHA-256 `98ad327a932ba47aafb9abd1cb336b7a68a92866c5a42a8f5c56c4365250cc45`; full regression therefore includes all old 214 methods and the new 31 together on the same snapshot.

Environment: CPU, Python 3.10.12, Torch 2.14.1+cu130, backend 1.3.3, Linux x86_64, eight Torch threads. CUDA build 13.0 is package metadata, not CUDA execution. Targeted timestamps: 2026-12-12T10:25:27.092043+00:00 to 10:25:34.401619+00:00. Full timestamps: 2026-12-12T10:25:38.352541+00:00 to 10:25:56.647991+00:00 (18:25 Asia/Shanghai). Durations are verification records, not throughput benchmarks.

## Archived artifacts

| Artifact | Original source / SHA-256 |
| --- | --- |
| [31-method report](2026-12-12-fuel-31-tests-cpu.json) | outputs/backend-tests/fuel-cpu/summary.json; e5263439882c6bacbf63c1b860d2832974d2b59d947ccd1e0bbb308fb2be44af |
| [31-method log](2026-12-12-fuel-31-tests-cpu.log) | outputs/backend-tests/fuel-cpu/tests.log; 68a9765aec26419f65f15b567d84d027c925e2a6c0dfe08d3e632f364f93fa6a |
| [245-method report](2026-12-12-generic-backend-245-tests-cpu.json) | outputs/backend-tests/fuel-regression-cpu/summary.json; a9624268f30e2d230461b78ac1127096521299cba55cd36f86113c03fec97cab |
| [245-method log](2026-12-12-generic-backend-245-tests-cpu.log) | outputs/backend-tests/fuel-regression-cpu/tests.log; 34ec649c3187b6d524ddfb48047a63ac1975a88a0ee4767263ac67ec10922996 |

Reports and logs were copied verbatim. Original commands:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --module fuel dynamic_mass fuel_simulation fuel_assembly --output-dir outputs/backend-tests/fuel-cpu
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --output-dir outputs/backend-tests/fuel-regression-cpu
```

## Accepted scope

| Tests / requirement | Passed methods | Declared coverage |
| --- | --- | --- |
| TST-335 / BKE-030 | 8 | Reservoir bounds/reserve/shortage, cold refill accounting, numeric projection budget, ownership, dtype/batch and invalid inputs. |
| TST-336 / BKE-031 | 7 | Gross properties/rates, intrinsic inertia/finite differences, open-system momentum flux, moving-CG-label kinematics, no-flow reduction and diagnostics. |
| TST-337 / BKE-032 | 9 | Analytical variable-mass trajectories, depletion, sampled demand/controller timing, joint rollback, partial reset/checkpoint and owned readouts. |
| TST-338 / BKE-032 | 7 | Dry/gross initialization and CG loads, per-row data/velocities, fuel/mass/function bindings, combined checkpoint identity, schema/initial-state and float32 batch. |
| Previous method groups | 214 | Existing declared math/physics/runtime/model/contact regressions on the updated shared code. |

TST-329 targeted/full CPU discovery and artifact recording are evidenced on this source revision. BKE-030–032 declared CPU subsets Passed. The current 245-method CUDA run and shared constant-mass native comparison matrix remain Pending user execution. Earlier GPU/native reports identify earlier sources and are not expanded to this revision. Full FDM-010, native FGTank parity, slosh/relative-flow physics, arbitrary hardware, isolated installation, performance, aircraft/training and manual reviews remain separate.

## Next user-run check

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --device cuda:0 --output-dir outputs/backend-tests/fuel-regression-cuda-0
```

Purpose: full 245-method CUDA regression including the fuel increment. Require all methods completed/passed without skips/errors/failures, unchanged sources and actual CUDA device. Estimated seconds to a few minutes, around 1 GB host RAM plus approximately 1–3 GB CUDA context/libraries and allocations. Outputs: tests.log/summary.json in the named directory. No native build/network/training. After it passes, use the existing generated reference and fresh report paths in [contract 21](../21-fuel-and-variable-mass.md) for the four constant-mass native cells; those reference cases do not verify native fuel equivalence.

Traceability: BKE-013–032 and declared NUM/FDM/SIM subsets, SCP-006/008–011/017/020, VAL-001/003/009/011; TST-003/004/227/329/333/335–338 and existing counted method groups. This archival update changes no implementation, test, dependency, tolerance or test count. The assistant only read/copied artifacts and edited English records.
