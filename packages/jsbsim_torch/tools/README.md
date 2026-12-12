# Backend offline and verification tools

These user-run tools support verification, native reference data and performance measurement without introducing native JSBSim into the backend training hot path.

| Tool | Purpose | Contract |
| --- | --- | --- |
| verify_generic.py | Full or selected unittest execution, explicit device selection, logs, environment/source records and strict JSON status. | [Generic verification](../../../requirements/18-generic-verification.md), TST-329. |
| benchmark.py | No-external-force rigid-body throughput, partial reset cost and CUDA allocation; not complete-aircraft performance. | [Test guide](../tests/README.md), TST-310. |
| export_reference.py and native_reference/ | Export fixed-baseline sources into a separate build directory, construct a C++ module reference producer and save attributed data. | [Native reference](../../../requirements/14-native-module-reference.md), TST-312. |

The native comparator is `jsbsim_torch.validation.reference` (TST-313). Scripts do not imply automatic aircraft trim/trajectory conversion. Commands, resources and output locations are in the linked contracts. Verification execution belongs to the user unless explicitly authorized otherwise.

[CUDA/native workflow 20](../../../requirements/20-cuda-native-verification.md) orders the existing tools into full CUDA regression, one native export, CPU/CUDA float64 comparisons and float32 follow-up, with separate artifacts and unchanged tolerances. Traceability: BKE-002/005/015, TST-226/312/313/329/333/334, CHG-029.

Progress/evidence: [implementation ledger](../../../requirements/implementation-status.md). Traceability: SCP-002/008/010/011, BKE-008/015, VAL-009, TST-224/329 and CHG-023.
