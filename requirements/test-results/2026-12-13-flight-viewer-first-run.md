# First viewer-script result and batched pose correction

Date: 2026-12-13. CHG-075, VIS-002/003, NUM-002/003/004,
TST-372–374/376–378.

User-run evidence: `outputs/flight-viewer/cpu.lSE1Pg/`.
[Archived original logs, status and source manifest](2026-12-13-flight-viewer-first-run/).

| Stage | Recorded result |
| --- | --- |
| Backend simulation/state regression | Passed, 15 tests in 3.429 seconds. |
| Viewer unit/service suite | Failed: 12 tests in 1.280 seconds, 11 successful and one error. |
| Playback scheduler/widget/lifecycle subset | Passed, five methods within that viewer run. |
| CLI routing and real loopback Viser/native service subset | Passed, three methods within that viewer run. |
| Common-panel test module, separate headless rollout, final source guard | Not reached because the script stops after the viewer failure; Pending user execution. |

The error is in `test_ned_to_enu_position_and_nontrivial_body_attitude`:
`torch.linalg.cross` requires operands with equal rank. The display adapter
passed its fixed frame quaternion with shape `[4]` and a batched body
quaternion with shape `[N,4]` into the existing quaternion multiplication.
Single selected-row display uses `[4]`, explaining why browser operation
worked while the batch case failed. No aircraft dynamics fault is inferred.

The correction explicitly expands the fixed frame quaternion to the input
quaternion shape in `viewer/flight_scene.py`. Backend quaternion math and
physics are unchanged. The existing test method now covers scalar, singleton,
multi-row and nested batches in float32/float64, using varied nontrivial
attitudes and checking matrix composition, unit determinant, sign equivalence,
dtype and device. Total viewer method count stays 12.

Ruff formatting/scoped `E4,E7,E9,F,I` checks on the two edited Python files
Passed. The assistant did not execute a test, viewer, inference or simulation.
The original overall Failed record is preserved; corrected runtime acceptance
is **Pending user execution**. Retry the existing
`bash tests/integration/verify_flight_viewer.sh` from the repository root.
Allow approximately 1–5 minutes on CPU and up to 4 GiB RAM after dependencies;
the retry writes a fresh `outputs/flight-viewer/cpu.<suffix>/` evidence directory.
