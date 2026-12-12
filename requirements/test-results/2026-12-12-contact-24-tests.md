# Generic contact verification: 24 tests passed

Recorded on 2026-12-12 (Asia/Shanghai), CHG-027. The user executed the contact reporting runner; the assistant inspected and archived its generated artifacts without running project logic.

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --module terrain contact contact_simulation --output-dir outputs/backend-tests/contact-cpu
```

Result: **24 methods Passed on CPU**, with zero failures, errors, skips, expected failures or unexpected successes. unittest duration: 5.539 s; runner wall time: 9.087956025003223 s. These durations are verification records, not throughput benchmarks.

| Artifact | Original location / SHA-256 |
| --- | --- |
| [Structured report](2026-12-12-contact-24-tests.json) | outputs/backend-tests/contact-cpu/summary.json; 3cb418512eb399a4cf69fb7a58a1621b824b8a823ba9be22103e80c6a83543a6. |
| [Runner log](2026-12-12-contact-24-tests.log) | outputs/backend-tests/contact-cpu/tests.log; b9ab133b478486abe080457ba7827475837913dd4982316d20a096b3b3fdd160. |

Environment: CPU, Python 3.10.12, Torch 2.14.1+cu130, backend 1.3.3, Linux x86_64, eight Torch threads. CUDA build 13.0 is recorded package metadata, not CUDA execution evidence. Peak process RSS: 584699904 bytes. Recorded timestamps: 2026-12-12T08:17:20.265241+00:00 to 08:17:29.355315+00:00 (16:17 Asia/Shanghai).

The runner records sources_unchanged=true and source-set SHA-256 `baf6e511c98d714b1b28c87c4e5019f77912555b1248cb7f4b5a731dd9324430`. Static archival inspection confirmed that the recorded hashes for terrain.py, contact.py, dynamics/__init__.py, assembly.py, verify_generic.py and the three selected test files match the current files. No implementation or script was changed during archival.

| Test / requirements | Passed | Evidence scope |
| --- | --- | --- |
| TST-330 / BKE-027 | 6 | Signed/sloped/translating planes, per-row queries, configuration/readout ownership, float32 and invalid metadata. |
| TST-331 / BKE-028 | 9 | Analytical normal/friction loads, slip work/bound, moving ground, rotation/CG/frame/datum handling, row diagnostics, ownership and batch/dtype behavior. |
| TST-332 / BKE-029 | 9 | Static support, analytical oscillator/refinement, drop/rebound energy/refinement, moving-platform stage times, ballistic separation, partial reset/replay/batch agreement, current CG, fault quarantine and strict schema/identity. |
| TST-329 | Not a method | The extended three-module selection and successful report/log/source recording are evidenced. Other runner branches remain separately assessed. |

The declared contact subsets have CPU pass evidence for this snapshot. Full 214-method regression was not part of this command and remains pending. Earlier 190-method evidence applies to earlier sources; no complete successful 214-method run is inferred. This does not establish native JSBSim landing-gear equivalence, complete FDM-012, static wheel constraints, CUDA, isolated installation, performance, training or stability for arbitrary model parameters. Manual review TST-225 remains pending user review.

Traceability: BKE-027–029, FDM-001/002/008/012, NUM-002–008, SIM-001–008/011, SCP-006/008–011/017/020, VAL-001/003/009/011; TST-003/004/225/329–332. Scope, expected values and tolerances are in [contract 19](../19-generic-ground-contact.md).
