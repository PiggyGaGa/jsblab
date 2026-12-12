# Generic backend verification: 189 passed, one fixture error

Recorded on 2026-12-12 (Asia/Shanghai), CHG-024. The user executed the full reporting runner. The assistant read and archived the supplied output and existing generated artifacts without rerunning project logic.

## Evidence

| Artifact | Source / SHA-256 |
| --- | --- |
| [Pasted terminal output](2026-12-12-generic-backend-190-tests-failed.txt) | Attachment a09282d4-fd1b-429e-a9bc-9d99d82f5ca8/Pasted text.txt; 674e610c8d5e70f9ac6f02ff24ff2b96b71fbb1b7f026878fca5b9581662e040. |
| [Structured report](2026-12-12-generic-backend-190-tests-failed.json) | Copied from outputs/backend-tests/verify-all-cpu/summary.json; 6799466c2aeb18b1a632dbf082f763f9fa72d82f3e4ed3dd037230d28d92a5b3. |
| [Runner log](2026-12-12-generic-backend-190-tests-failed.log) | Copied from outputs/backend-tests/verify-all-cpu/tests.log; 4ebb3fcf6fc9c11c44d8a8dd5da63633a10a62c68ad103158e1127c75a492765. |

Command:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py
```

Result: **190 methods executed, 189 individually ok, zero assertion failures, one error, no skips/expected failures/unexpected successes. Overall FAILED.** unittest duration: 8.719 s. Runner wall time: 12.209698377002496 s, including setup/report work. These are verification durations, not throughput benchmarks.

Environment recorded by the runner: CPU, Python 3.10.12, Torch 2.14.1+cu130, backend 1.3.3, Linux x86_64, eight Torch threads. CUDA build 13.0 does not establish CUDA execution. Process peak RSS: 601210880 bytes. Execution timestamps: 2026-12-12T05:30:32.639478+00:00 to 05:30:44.851884+00:00.

The report records sources_unchanged=true and source-set digest `4d7d4f45749991da8b7daf1e62a2b022bec4cdc340bcd03bedcb1db64b499e0e`. That digest identifies the failed-run source snapshot, before the CHG-024 fixture correction; the archived files are unchanged.

## Scope of individual results

| Test group | Passed | Errors | Evidence interpretation |
| --- | --- | --- | --- |
| Previous 116 methods, including TST-318/319 | 116 | 0 | CPU regression and 3D-table/import coverage passed for the recorded snapshot. |
| TST-320 random streams | 8 | 0 | CPU known-answer/oracle/distribution and lifecycle checks passed. |
| TST-321 wind | 7 | 0 | Declared wind/OU checks passed. |
| TST-322 auxiliary | 6 | 0 | Declared local-flow/flight-quantity checks passed. |
| TST-323 shaft | 8 | 0 | Declared load/momentum/work checks passed. |
| TST-324 control systems | 10 | 0 | Declared linear/PID/delay/helper checks passed. |
| TST-325 sampled runtime | 7 | 1 | Group failed because the overflow fixture raised before fault-handling assertions. |
| TST-326 parameters | 6 | 0 | Declared parameter transactions passed. |
| TST-327 assembly | 13 | 0 | Declared assembly/checkpoint/lifecycle checks passed. |
| TST-328 initialization | 8 | 0 | Declared initial-state checks passed. |
| TST-329 runner | Not a method | Not a method | Failure-reporting, environment/source and artifact paths are evidenced. A complete successful run and all infrastructure branches are not established. |

Individual pass evidence does not turn the failed suite into a pass or establish complete JSBSim, cross-device, native-reference, isolated-installation, performance or training acceptance.

## Error and correction

Failing method: `test_sampled_simulation.SampledSimulationTests.test_nonfinite_integrator_and_controls_preserve_sample_memory`.

The fixture used `torch.where(condition, 1e308, 0.)`. Its scalar-only branches were converted using the default floating dtype, which cannot represent 1e308. It raised `RuntimeError: value cannot be converted to type float without overflow` in the callback, before the intended finite-float64 derivative could overflow the RK stage. This output does not demonstrate a simulator fault-handling defect; that specific coverage was not reached.

CHG-024 constructs both branches with full_like/zeros_like of the explicit local-state tensor, preserving float64. The derivative remains finite, dt=10 retains the intended integrator overflow, and assertions still check row-local FAULT_STATE, memory rollback and subsequent invalid-control handling. No backend code, dependency, global dtype, tolerance or assertion was changed. **The correction is pending user execution.**

Targeted rerun (eight methods, CPU default, estimated seconds to tens of seconds with Torch startup):

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --module sampled_simulation
```

Default new artifacts: outputs/backend-tests/verify-modules-cpu/tests.log and summary.json. Other 189 individual results remain historical evidence; this rerun does not itself claim a fresh full 190-method pass. Existing native TST-312/313, isolated TST-109, benchmark TST-310 and CUDA acceptance remain separate.

Traceability: SCP-006/010/011, BKE-024, NUM-007/008, SIM-004/005/007/011, VAL-001/003/009/011, TST-003/004/224/325/329. Other individual groups retain their own requirement mappings.
