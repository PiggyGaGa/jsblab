# Progress and evidence review — 2026-12-13

Traceability: SCP-006/010/011/013/014/022/023, RL-001/006/007/009,
VAL-003/005/006/009, TST-354/357/358/359–363/368/369, CHG-066/067.

This review reads existing files only. The assistant did not run tests,
training, inference, benchmarks, numerical comparisons or project imports.
Original status files are preserved. Source-hash comparisons are static file
inspection, not new numerical acceptance.

## Implementation and working-tree boundary

- At the CHG-066 review, branch: `develop`; HEAD: `1411ce0c1a096faef9de27c6d12785ee4a1c4b70`
  (`Complete the generic flight training foundation`).
- At that review, later aircraft, copied-framework adaptation, cleanup and
  documentation work remained uncommitted. A Git HEAD alone does not identify
  those source revisions. Subsequent CHG-068 static commit preparation is
  [recorded separately](2026-12-13-precommit-static.md).
- The flight registry, native batched environment, rsl-rl runner and headless
  train/play/resume/export interfaces are present. Recent source cleanup and
  optional import changes have no complete post-cleanup regression evidence.
- The user explicitly chose to retain optional MuJoCo sensor/viewer bindings
  as future port references. They are not native flight rendering/sensing
  capabilities. Licenses, notices and provenance remain necessary.
- [Current review source manifest](../references/jsblab-review-source-2026-12-13.sha256)
  captures jsblab Python sources, project test/script sources and workspace
  metadata. It is a review snapshot, not proof of the exact source loaded by
  an already-started process.

## Historical evidence recovered from existing outputs

| Evidence | Recorded outcome | Scope and limit |
| --- | --- | --- |
| `outputs/piston-aircraft/cpu.oiRI8v` | Aircraft integration 31/31 Passed in 2.800 s; backend 245/245 Passed in 15.048 s; source guard Passed. | Earlier source selection, before copied-framework cleanup. Includes the corrected TST-354 mass-accessor test. The current aircraft-only script selects 27 methods; this is not a new 31-method run of that script. |
| `outputs/milestone2/full.VxEiY6/environment-and-ppo.log` | 23/23 Passed in 0.585 s. | Earlier environment fixture, not the current 18-method fixture. |
| `outputs/milestone2/full.VxEiY6/native-comparison.json` | All six declared short open-loop C172P criteria Passed. | Short aircraft trace only; not complete JSBSim equivalence or learned-policy validation. |
| `outputs/milestone2/full.VxEiY6/training/training.json` | 300 loss records; last iteration 299; parameter change 0.4691396951675415; actor/export error 2.2351741790771484e-08. | Legacy `jsblab-track-run/v1` interface, 256 environments, CUDA, seed 0. `restored_iteration` is null. |
| `outputs/mjlab-port/smoke.ryBGSH` | 26 CPU functional methods Passed, including real PPO, export equality and continuation. Overall source guard Failed. | New copied-framework interface before subsequent cleanup. [Existing archived report](2026-12-13-mjlab-port-smoke.md) remains authoritative. |

The legacy full-run status file ends with `train Passed`. There are no recorded
inference, exported-inference, baseline-improvement or resume outcomes in that
directory. Do not infer either successful full acceptance or a particular
failure cause from this incomplete record. Training losses and parameter
changes do not establish tracking performance.

### Source and environment checks

The historical backend report records 82 source/input entries. At the CHG-066
review, static comparison found 81 unchanged, with only `uv.lock` differing.
Its backend Python source/test entries therefore matched the then-reviewed
files, but its dependency snapshot differed. Later CHG-068 formatting/lint
cleanup changes source bytes; this is not a byte-identity claim for that later
revision.
The aircraft harness's before/after manifests are identical; the current
`tests/integration/test_piston_aircraft.py` also matched its recorded hash at
CHG-066, before subsequent formatting.
These findings support the historical test scope, not a new current-workspace
execution claim.

The backend report records Python 3.10.12, Torch 2.14.1+cu130 and CPU execution.
The legacy training metadata records Torch 2.14.1+cu130, jsbsim-torch 1.3.3,
jsblab 0.0.0, rsl-rl-lib 6.1.0 and `cuda:0`. The native comparison embeds its
reference source identities. Exact versions are experiment records, not new
installation restrictions.

### Native trace scope

| Criterion | Maximum absolute error | Recorded absolute tolerance | Result |
| --- | --- | --- | --- |
| Altitude, ft | 0.0099324179263931 | 3 | Passed |
| Body velocity, ft/s | 0.22449029432966183 | 8 | Passed |
| Body rates, rad/s | 0.017880033482926938 | 0.8 | Passed |
| Shaft speed, rpm | 105.16502860499577 | 250 | Passed |
| Fuel burn, lb | 0.0004533494880405442 | 0.003 | Passed |
| Both tanks consume fuel | Boolean criterion | Both true | Passed |

Original tolerances and results are unchanged. No new comparison was run.

## Current CUDA training artifact snapshot

Run directory:
`logs/rsl_rl/c172p_track/2026-12-13_17-45-04_milestone2/`.

The reviewed `run.json` and configuration files record:

- Task `Jsblab-Heading-C172P`, format `jsblab-run/v2`, device `cuda:0`, seed 42.
- 256 environments, 24 rollout steps, 300 requested updates; TensorBoard logger,
  save interval 50. This is the current README's larger training budget.
- Torch 2.14.1, jsbsim-torch 1.3.3, jsblab 0.0.0, rsl-rl-lib 6.1.0, tyro 1.0.17.

The artifact snapshot contains `model_0.pt`, a TensorBoard event file, configs,
run metadata and the tracked Git diff. It contains no `model_299.pt`, exported
policy or evaluation report. The checkpoint was not loaded and event files were
not evaluated. Process liveness and the latest in-memory iteration are not
established by this review. File presence demonstrates run artifacts, not
completed training or policy quality. Status for remaining training/evaluation
acceptance: **Pending user execution**.

### User progress update (CHG-067)

On 2026-12-13 the user reported that training had run for **38 epochs**. This
updates the live-progress account beyond the earlier artifact-only snapshot.
The term "epochs" is preserved as reported; it is not converted into an exact
zero-based checkpoint iteration. rsl-rl distinguishes learning iterations from
the PPO optimizer's internal epochs.

The configuration saves checkpoints every 50 learning iterations. Consequently,
the presence of only `model_0.pt` before the next scheduled save is compatible
with training progress and must not be treated as evidence that only one update
ran or that training stopped. No checkpoint was loaded or event log parsed for
this update. Training completion, final export, policy tracking quality and
continuation acceptance remain **Pending user execution**; no test is newly
marked Passed.

## Archived files

The [evidence directory](2026-12-13-progress-reconciliation/) contains:

- `legacy-aircraft/`: original statuses, logs, Git HEAD, source manifests and
  backend summary.
- `legacy-milestone2/`: original partial status, logs, Git HEAD, native reference
  and comparison, legacy run configuration and training metrics.
- `cuda-run-start/`: current run/configuration metadata and a point-in-time
  artifact listing. This archive is not a live training-status feed.
- `current-source-audit.sha256`: current lockfile and aircraft-test hashes used
  to document source-scope differences.

No checkpoint binaries or TensorBoard event files are copied. Historical
failures, especially CHG-056's initial aircraft error and CHG-061's failed
source guard, remain preserved.

## Remaining acceptance

1. Current copied-framework regression and source guard: Pending user execution.
2. Optional sensor/viewer import-boundary checks (TST-369): Planned; no new
   executable script is introduced by this documentation review.
3. Current CUDA run completion and usable checkpoint/export: Pending user execution.
4. Matched checkpoint/export/baseline evaluation, full-horizon tracking criteria
   and continuation: Pending user execution. Complete Milestone 2 is not Passed.
5. Reuse/provenance and cleanup manual review (TST-233/368): Planned.
