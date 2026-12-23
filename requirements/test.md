# 需求与测试计划

## Task/asset commit preparation (CHG-084)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-397 | SCP-006–014/018/019/022/023, ENV-015–017, FDM-008/009, APP-001–009 | Review the accumulated research/roadmap, basic_control relocation and editable-asset changes for an English commit on develop and normal origin/develop publication. Preserve source/license attribution, numerical task contracts, independent asset roots, checkpoint identity and historical evidence; exclude raw outputs and environment/third-party artifacts. | Scoped formatting/lint Passed for 22 Python files; two runner shell-syntax and whitespace checks Passed. Manual content review is Planned. Runtime tests remain Pending user execution; publication is verified by Git after committing. |

This is static maintenance only; no project modules, tests, simulation, training,
inference, numerical comparisons or benchmarks are executed. CHG-082/083 retain
the exact earlier static scope and runtime/manual boundaries.

## Editable aircraft assets without fixed manifests (CHG-083)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-395 | SCP-006/007/008/010/011/014/022, FDM-008/009, BKE-008/012 | Run the existing XML/catalog tests with revised cases: valid airframe-byte and propeller-parameter edits load without a checksum manifest, current digests update, and a changed aircraft-local engine reference resolves without a catalog dependency-list edit. Keep unknown-ID, malformed/missing/unsupported XML, SI and propeller checks. The existing broader runner must no longer require deleted manifest paths. | Passed on CPU in `cpu.1hWzyp` (CHG-092). |
| TST-396 | SCP-006/007/011/014/022, FDM-008/009 | Manually review manifest origin/removal, mutable asset-root/catalog docs and historical TST-349/350 boundaries. Clarify the independent backend/task copies and distinguish removed baseline comparison from source metadata, normal XML checks, checkpoint identity and an explicit verification-run source guard. | Planned; pending user manual review. |

[Commands, purpose, estimates and outputs](../tests/integration/README.md#editable-aircraft-assets).
No new executable test file is introduced. The assistant does not execute tests,
training, inference, simulation or numerical comparisons.
Static parsing/formatting/scoped lint, catalog JSON/path and documentation-link
inspection, manifest removal, shell syntax and whitespace checks Passed. No
project import occurred during that review. See CHG-092 for the subsequent CPU run.

## Objective-based task families (CHG-082)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-393 | ENV-015–017, SCP-006/008/011/012/022/023, APP-001–009 | Manually review the final basic_control name merging rate/attitude/flight-state control; four unregistered future families; mjlab shared factory/mdp/config-per-aircraft structure; README family/roadmap distinction; source map and original digests; preserved IDs, numeric settings, provenance and current/historical evidence boundaries. | Planned; pending user manual review. |
| TST-394 | ENV-015–017, SCP-013/014/022/023, ENV-001/005–008/013/014, RL-001/006/007/009, TST-355/356/359–363 | Run existing CLI/registry and XML/task checks after relocation, including added train/play command isolation, both discovered C172P profiles and generic factory entity binding. Existing environment regression checks timers/reset, observations/VecEnv and faults through canonical MDP imports; optional smoke covers train/play/export/resume. Preserve existing counts and numeric tolerances. | Pending user execution. Historical passes do not accept this relocated source. |

[Contract 28](28-task-organization.md#user-run-verification) gives exact commands,
purposes, CPU/RAM/time planning estimates and evidence paths. No new executable
test files are added. The assistant does not execute project logic or tests.
[Static maintenance record](test-results/2026-12-14-task-layout-static.md):
definition/registration AST comparisons, syntax and scoped formatting/lint
Passed. These results do not change TST-393/394's manual/runtime status.

## README collaboration section removal (CHG-081)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-392 | SCP-006/008/010/011/018/019/023 | Manually review that the README Collaboration heading, its paragraph and section-local traceability note are removed at the user's request. Preserve all other README content, AGENTS.md and the underlying collaboration requirements. | Planned; pending user manual review. Documentation only; no executable test or runtime status change. |

## Roadmap methods and capability/reuse columns (CHG-080)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-391 | SCP-002/005–008/010–014/022/023, APP-001–009, VAL-001–009 | Manually review recommended traditional/RL/hybrid methods for all five stages, with numerical validation distinguished from controller selection. Confirm separate mjlab reuse and jsblab capability columns, dated ledger consistency and local source references. Preserve the zero-action-only policy baseline, physical/component/task distinction, and MuJoCo sensor versus native flight boundary. Record the user-requested README status snapshot as a narrow exception to the normal separate-ledger rule. | Planned; pending user manual review. Documentation only; no executable test or new runtime result. |

Review [README roadmap](../README.md#development-roadmap),
[detailed method/reuse explanations](../docs/research-roadmap.md#staged-development-plan)
and [capability ledger](implementation-status.md#roadmap-capability-snapshot-chg-080).
Only text/source inspection is performed; no project logic or tests are run.

## Research review and development roadmap (CHG-079)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-390 | SCP-002/005–008/010–014/022/023, APP-001–009, VAL-001–009 | Manually review the English README research comparison and five-stage roadmap, their detailed guide and documentation-index link. Check all seven project attributions, distinguish published results from repository features, separate simulation scale from complete training, and preserve physics/controller/gradient/multi-agent evidence boundaries. Confirm reusable components, classical baselines, native references, rsl-rl/mjlab reuse and user-run verification remain the governing contracts. Keep implementation progress in the existing ledger. | Planned; pending user manual review. Documentation only; no executable test is added and no runtime acceptance status changes. |

Review targets: [README research comparison](../README.md#related-research),
[README roadmap](../README.md#development-roadmap) and
[detailed guide](../docs/research-roadmap.md). The assistant performs text/source
inspection only; no project logic, tests, training, inference, numerical
comparisons or benchmarks are executed for this change.

## Viewer commit preparation (CHG-078)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-389 | SCP-008/010/011/014/016/023, VIS-001–012, VAL-009 | Manually review accumulated source/docs/notices/optional dependencies and archived evidence for the English viewer commit on develop. Preserve ignored raw experiment artifacts and distinguish historical passes from unexecuted new spatial/layout checks. No executable test is added. | Formatting/scoped Ruff and Python 3.10 syntax Passed for all 23 changed/new Python files; shell syntax and whitespace Passed. Manual content review is Pending user review. Runtime/browser checks remain Pending user execution. |

## Spatial trajectory charts (CHG-077)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-385 | VIS-011, NUM-002/003, VAL-009 | Plotly 2D/3D paths use actual chronological ENU points, including loops/decreasing x; show newest and oldest-retained markers; preserve metric axis proportions, valid empty/singleton cases and finite shape validation; write figure JSON evidence. | Pending user execution. |
| TST-386 | VIS-012, SCP-023, ENV-001 | Share bounded trail data, retain all samples under throttled rendering, deduplicate, refresh row/episode/clear boundaries immediately, preserve view revisions, enqueue per-plot Fit resets and clean up native handles idempotently. | Pending user execution. |
| TST-387 | VIS-011/012, SCP-008/013/014/016/022/023, RL-006 | Optional/lazy Plotly and real Viser add_plotly handles are wired to the native scene's exact trail; two spatial panels coexist with central Attitude and auxiliary attribute History. Existing native/backend/headless regressions remain in the user runner. | Pending user execution. |
| TST-388 | VIS-011/012, VAL-009 | Manual browser inspection of 2D/3D spatial paths, turns/loops, metric orientation/height labels, latest point, independent navigation/Fit, pause/reset/clear/row switch and central fixed attitude, with attribute histories on an auxiliary page. | Pending user execution. |

User commands and planning resources are in
[contract 27](27-flight-viewer.md#independent-spatial-trajectory-panels-chg-077).
The assistant resolves dependency metadata and performs static checks only;
no tests, figures, browser/viewer, policy or simulation are executed.

## Separate flight views and native components (CHG-076)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-381 | VIS-008, SCP-023, NUM-002/003 | Verify fixed-origin attitude display under large displacement/history, preserved world data and quaternion, hidden world trail/grid, independent camera offsets/presets and no physics step caused by view changes. | Pending user execution. |
| TST-382 | VIS-009, SCP-014/022, ENV-001 | Verify public native read-only widget composition, N/A/NaN handling, no invented bounds, sliders/ratios, non-clamped out-of-range readings, capacity changes and selected-row fuel metadata. | Pending user execution. |
| TST-383 | VIS-008–010, SCP-008/012/023, RL-006 | Extend actual Viser/native service to independent panel and mode lifecycle, real numeric/progress components, initially active reused plots, reset/row history behavior, JSON snapshots and no MuJoCo/mjviser imports. Preserve earlier batch-transform regression and headless checks. | Pending user execution. |
| TST-384 | VIS-008–010, VAL-009 | Manual browser review of long-run attitude readability, independent position panel layout, modes/orbits, read-only components, valid capacities/bounds/N/A and cleanup; no unsupported dual-3D or custom aviation instruments. | Pending user execution. |

The existing `bash tests/integration/verify_flight_viewer.sh` now includes
`test_flight_display.py`. CPU, approximately 1–5 minutes after downloads, up to
4 GiB RAM. Evidence: `outputs/flight-viewer/cpu.<suffix>/`. Browser review is
separate. [Contract and reuse mapping](27-flight-viewer.md#separate-attitude-position-and-native-readouts-chg-076).
No assistant runtime checks are performed; earlier failures stay recorded.

CHG-077 read-only reconciliation also recovered the historical cpu.EqRnkf
overall Passed rerun (15 backend, 12 viewer and 8 panel methods plus separate
headless/source guard). This supersedes earlier Pending statements for the
original rerun only; current layout/spatial changes remain Pending user
execution. [Source/evidence boundary](test-results/2026-12-14-spatial-trajectory-static.md#earlier-user-run-rerun-recovered-during-inspection).

CHG-075: the first user-run viewer script passed 15 backend simulation/state
tests, then Failed the viewer suite (11 successful methods, one batched-pose
error). Playback and real-service/CLI subsets passed within that run; the
common-panel module, separate headless rollout and source guard were not
reached. The frame-quaternion expansion correction and broader batch/dtype
cases are prepared; rerun is Pending user execution.
[Original evidence and correction scope](test-results/2026-12-13-flight-viewer-first-run.md).

## Common flight panels and source notices (CHG-073)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-376 | VIS-005/006, NUM-002/003, RL-006 | Read selected flight state without stepping, RNG mutation or command/reward/observation/recorder access. Distinguish airspeed/ground speed, heading/track and local/MSL/AGL height under nonzero wind. Serialize only finite values or explicit unavailable values. | Pending user execution. |
| TST-377 | VIS-006, SCP-014/022, ENV-001 | Aircraft-owned bindings expose shared piston rotor/fuel signals and optional missing fields. Show input/processed/clipped action semantics, clear stale action rows after reset, leave missing actual response N/A, and handle low-speed undefined angles. | Pending user execution. |
| TST-378 | VIS-005/007, SCP-008/012/023 | Reuse actual mjlab ViserTermPlotter in a native service, prevent MuJoCo/mjviser imports, deduplicate samples and clear histories across reset/selection; escape labels, preserve playback and serialize common-panel session snapshots. | Pending user execution. |
| TST-379 | VIS-005–007, VAL-009 | Manual browser review: inspect Flight/Controls/Systems/History/Playback, reference units and N/A, selected-row updates, plots/pause/single-step/reset, Top/Side/Orbit cameras, identity/policy and cleanup. Task target/reward/success panels must be absent. | Browser startup/display Passed (user-reported), CHG-074. Remaining manual checklist is Pending user execution; no automated pass is inferred. [Report scope](test-results/2026-12-13-flight-panel-browser.md). |
| TST-380 | SCP-008/023, VAL-009 | Manual review of LICENSE.jsblab/NOTICE.jsblab identity, retained upstream license/headers, source/adaptation references and separate Isaac Lab/JSBSim asset notices. | Pending user manual review. Static preservation evidence is separate from this review. |

Run `bash tests/integration/verify_flight_viewer.sh` from the repository root.
CPU, approximately 1–5 minutes after downloads, up to 4 GiB RAM; logs and source
records: `outputs/flight-viewer/cpu.<suffix>/`. The user executes the checks.
[Contract and source mapping](27-flight-viewer.md#common-flight-panel-extension-chg-073).
No assistant tests, server, viewer, training or inference are run.

## Native flight browser viewer (CHG-072)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-372 | VIS-002/003, NUM-002/003/004, BKE-001 | Backend subset snapshots preserve row order, ownership, dtype/device and index validation; NED-to-ENU positions and composed attitude pass known and nontrivial scalar/batched float32/float64 cases; trails are bounded, deduplicated and broken across episodes/rows; scene reads only the selected row and never mutates state. | First user run Failed the batched-pose case; the 15-method backend regression and other geometry methods Passed. CHG-075 explicitly expands the frame quaternion; corrected runtime result Pending user execution. |
| TST-373 | VIS-001/004, SCP-023, ENV-001 | Reuse the actual BaseViewer scheduler and shared mjlab Viser callbacks. Verify paused single-step, queued actions, speed/budget behavior, reset, faults including unselected rows, camera orbit/follow, external-server ownership and idempotent cleanup. | Passed, five user-run methods in cpu.lSE1Pg, CHG-075. The enclosing viewer suite Failed its separate batch-transform case; no overall pass is inferred. |
| TST-374 | VIS-001–004, RL-006/009, SCP-013/016/022/023 | Typed CLI defaults to headless and routes Viser playback through the existing policy path; interactive report is distinct from acceptance metrics. Real Viser service renders native selected poses, handles reset and selection, and shuts down. Existing bounded headless play still writes evaluation metrics. | CLI/routing/native-service portion Passed, three user-run methods in cpu.lSE1Pg, CHG-075. Separate headless rollout and overall/source guard remain Pending user execution; the script stopped at the batch-transform error. |
| TST-375 | VIS-001–004, SCP-008/012/023, VAL-009 | Manual review of source reuse/provenance and actual browser aircraft orientation, trail, camera, playback controls, episode/environment discontinuities, checkpoint/export loading and graceful stop. | Pending user execution. Browser interaction is not established by API tests. |

[Contract, resources and boundaries](27-flight-viewer.md),
[browser guide](../docs/flight-viewer.md). User command:
`bash tests/integration/verify_flight_viewer.sh`; outputs:
`outputs/flight-viewer/cpu.<suffix>/`. The assistant updates the dependency lock
and performs static source inspection only; no tests, server, inference or
training are run. Earlier policy results do not validate this new viewer.

CHG-071: user-run checkpoint/export inference, both matched baseline gates and
one-update continuation workflows Passed for the recorded CUDA configuration.
TST-358/363 CUDA workflow portions and TST-371 packaging/inference retry are
Passed within the [reviewed evidence scope](test-results/2026-12-13-policy-acceptance.md).
This supersedes earlier Pending statements for these operations only; the
historical Failed source guard, full regression and broader quality limits remain.

## License-file packaging repair (CHG-070)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-371 | SCP-008/009/016/023, ARC-012 | Review the package license-file names and retained upstream attribution, then retry the existing checkpoint inference command with `uv run --locked --package jsblab play`. Metadata generation must succeed and the rollout must produce `evaluation.json`. | Passed for the user environment, CHG-071: checkpoint and export reports are present with full 299-step rollouts. The initial metadata failure remains recorded. No isolated wheel build was tested; no build or inference retry was run by the assistant. |

This repair changes packaging/provenance references only; it adds no executable
test script and does not establish policy quality or checkpoint/export parity.

CHG-069: the user reports completed CUDA training; scalar logs reach iteration
299 and final checkpoint/export files are present. The 300-update training
phase is completed. TST-358/363 inference/export agreement, matched baseline
tracking, fault checks and continuation remain Pending user execution.
[Completion evidence and source boundary](test-results/2026-12-13-training-completed.md).

CHG-067: the user reports the current training run has reached **38 epochs**.
Preserve this as user-reported progress, not an exact checkpoint index or a new
test pass. The 50-learning-iteration checkpoint interval explains why the earlier
artifact snapshot could contain only `model_0.pt`. TST-358/363 completion,
evaluation and full acceptance remain Pending user execution.
[Progress update](test-results/2026-12-13-progress-review.md#user-progress-update-chg-067).

CHG-066 reconciles current source cleanup and existing artifacts without running
project logic. Historical corrected aircraft integration **31/31** and backend
**245/245** Passed; the short C172P native trace Passed six criteria. A legacy
300-update CUDA run has training/export evidence but no completed inference/
baseline/resume pipeline record. The current CUDA run has start/checkpoint
artifacts only in the review snapshot. Current framework regression and complete
Milestone 2 acceptance remain **Pending user execution**. TST-368 manual review
and TST-369 optional-import checks are **Planned**.
[Evidence, scope and archives](test-results/2026-12-13-progress-review.md).

CHG-064 deletes the copied jsblab terrain generator and visualizer, obsolete
terrain event callbacks and associated references. Native jsbsim_torch ground/
contact implementation and tests are unchanged. TST-366 manual review is
Planned; existing flight core (25 methods) and native terrain/contact
TST-330–332 (24 methods) are Pending user execution for this revision.
[Commands, resources and output paths](26-upstream-content-cleanup.md#user-run-terrain-removal-verification-chg-064).

CHG-063 further removes locomotion/imitation task packages and their evaluator,
arm IK, tendon randomization/actions, muscle physiology, tactile arrays and
stair/footstep terrain specializations. TST-365 source/test-scope manual review
is Planned. The retained 26-method flight CPU smoke is Pending user execution
for this revision. [Second-pass cleanup and test audit](26-upstream-content-cleanup.md).

CHG-062 removes unrelated robot tasks/configurations/demos and robot presets
from retained tools. [Cleanup scope and retained purposes](26-upstream-content-cleanup.md).
TST-364 manual review is Planned. The existing TST-359/362 discovery checks and
26-method smoke regression including TST-363 are Pending user execution for
this cleanup revision. Earlier CHG-061 results below remain scoped to their
recorded source snapshot.

CHG-061: **26/26 CPU functional methods Passed** in the user-run port smoke
suite: 18 environment/PPO, three CLI/registry, four task and one real training
workflow method. **The overall shell run Failed its source-consistency guard**:
nine inactive robot Python files were removed during execution. Retained source
bytes were unchanged. Export error was zero and continuation restored iteration
1 to 2. [Archived results and precise scope](test-results/2026-12-13-mjlab-port-smoke.md).
Earlier 23-method environment and other pass records below retain their original
revision scope. Full-horizon tracking, CUDA and native acceptance remain separate.

CHG-044/045: **Milestone 1 Passed**. CPU and CUDA checks passed. The corrected TST-109 isolated probe Passed after two initial failures at the package-location assertion. TST-228/229 Passed static review. [Milestone 1 evidence](test-results/2026-12-12-milestone1.md).

CHG-037: **245/245 CUDA methods Passed** on NVIDIA GeForce RTX 3060 in 38.018 s with zero failures, errors, or skips. [Archived CUDA report/log](test-results/2026-12-12-fuel-cuda-verification.md) records matching unchanged sources with the [31/245 CPU runs](test-results/2026-12-12-fuel-cpu-verification.md). CHG-044 subsequently passed the post-fuel constant-mass native regression.

Latest result, CHG-034: **both CPU/CUDA float32 native reports Passed all 12 metrics**. The complete TST-334 CPU/CUDA x float32/float64 matrix is **4/4 Passed**, with zero failed/nonfinite elements, original tolerances and matching native-reference/backend digests. [Complete matrix, archived reports and errors](test-results/2026-12-12-native-comparison-matrix.md). The planned CUDA/native execution stage is complete for the declared native subset and recorded RTX 3060. No assistant verification or code/dependency/tolerance change; manual review, isolated installation, performance and additional native-module coverage remain separate.

Earlier results, CHG-031: all 214 CUDA methods Passed on NVIDIA GeForce RTX 3060 in 32.540 s, and corrected native generation TST-312 Passed with attributed v1.3.3 data. [Reports, reference and logs](test-results/2026-12-12-cuda-and-native-generation.md). The CUDA Python source-set digest matches the complete CPU run; the corrected C++ helper has separate provenance.

Historical CHG-030 records the failed protected-constant compilation and its fix. [Failed log and diagnosis](test-results/2026-12-12-native-export-build-failed.md) remain unchanged; CHG-031 verifies the corrected helper's generation stage.

Latest result, CHG-028: **all 214 methods Passed in one complete CPU regression**, unittest duration 12.573 s. [Archived report and log](test-results/2026-12-12-generic-backend-214-tests.md) record Python 3.10.12, Torch 2.14.1+cu130, unchanged sources and zero failures/errors/skips. This includes all previous 190 methods, 24 contact methods, the corrected overflow fixture and shared assembly/exports. The recorded source digest matches the earlier 24-method contact run. TST-301–309/311/314–328/330–332 have current CPU pass evidence; TST-329 full-run reporting is evidenced. The assistant did not run verification. Native TST-312/313, benchmark TST-310, isolated/CUDA and manual reviews remain separate.

Earlier result, CHG-027: all 24 contact methods Passed on CPU in 5.539 s. [Targeted report and log](test-results/2026-12-12-contact-24-tests.md). Full discovery contains 214 methods and generic selection 98; current complete CPU pass evidence is CHG-028.

Earlier result, CHG-025: all eight TST-325 CPU methods passed, verifying the corrected overflow fixture. See [targeted report and log](test-results/2026-12-12-sampled-simulation-8-tests.md). The [earlier full run](test-results/2026-12-12-generic-backend-190-tests-failed.md) remains Failed with 189 individual passes and one fixture error. CHG-028 subsequently verifies those 190 methods together with the contact increment. Recorded versions are not installation pins; CUDA was not tested. Historical 51/64/94 records remain unchanged. The user executes verification; the assistant did not rerun it.

CHG-017 新增显式大气 profile、离线原生数据及比较工具。本轮 64 项覆盖新增 13 项和共享初始化修改后的回归；TST-312 原生构建/导出、TST-313 数值对照尚无用户执行证据，不能由单元测试通过替代。

CHG-019 新增命名连续组件、执行机构组和力系组合。CHG-020 已记录 TST-315～317 共 30 项及原有 64 项回归全部通过，包含公共导出、controls 和 Simulation 回调分发修改后的验证。契约见 [第 15 号文档](15-generic-composition.md)。人工审阅、原生对照、设备覆盖和性能仍单独验收。

CHG-021 新增三维查表和函数 XML 切片导入，TST-318/319 共 22 项及共享导出/解析修改后的完整回归预计 116 项，均待用户运行。上述 94 项结果仅对应 CHG-020，不自动适用于本轮修改。契约见 [第 16 号文档](16-three-dimensional-tables.md)。

CHG-023 delivered 74 methods for TST-320–328 and runner TST-329. CHG-024 records 73 of those passing and one TST-325 fixture error, together with all existing 116 methods passing. CHG-025 records all eight corrected TST-325 methods passing. Those individual CPU results apply to their respective recorded source snapshots. See [verification contract 18](18-generic-verification.md) and [implementation status](implementation-status.md).

## 执行与状态

- 每次变更引用需求编号、下表用例编号及变更记录编号；每项用例反向列出覆盖需求。
- 功能测试进入实现阶段后优先复用成熟测试工具，提供最小相关命令，不默认要求用户运行全部测试。
- 交付测试时说明用途、前置依赖、命令、预计 CPU/GPU/时间/内存资源、输出位置及通过标准；未知资源估计明确标为未知。
- 状态使用“计划（脚本未实现）”“待用户审阅”“待用户运行”“通过”“失败”。未运行不等于通过，用户提供的结果应记录日期、环境、结果摘要和证据位置。
- 下列治理项为人工审阅；无需编写或执行脚本。助手阅读文件不代表用户已确认通过。

## 协作约束审阅

| 用例编号 | 需求 | 人工审阅标准 | 当前状态 |
| --- | --- | --- | --- |
| TST-001 | SCP-008 | 新增实现说明成熟组件能否复用，以及必要自研部分的原因。 | CHG-015 已提供通用实现及复用说明，人工审阅仍待用户确认。 |
| TST-002 | SCP-009、RL-001、DEC-006 | 依赖策略采用公共接口与必要兼容范围；精确版本限制有证据，实验版本记录独立。 | 待用户审阅。 |
| TST-003 | SCP-010 | 有测试前通知和交付信息，执行主体符合用户要求，结果来源真实。 | 待用户审阅；本次未运行测试。 |
| TST-004 | SCP-011、VAL-009 | 每次变更具有需求与用例编号、执行状态和证据，文档变更也可追溯。 | 待用户审阅。 |
| TST-005 | SCP-012 | 不明确设计可追溯到实际参考的 mjlab 文件及取舍，未解决项仍保留待确认。 | 待用户审阅；CHG-003 已记录本地 mjlab 参考位置及架构取舍。 |

## 功能验证计划

| 用例编号 | 覆盖需求与验收 | 计划验证内容 | 当前状态 |
| --- | --- | --- | --- |
| TST-101 | NUM-001～010、FDM-001～002、VAL-001 | 单位、坐标、解析运动及数值收敛。 | 通用子集 TST-301～305/309 已由用户运行通过（CHG-016）；全球坐标等未覆盖部分仍计划，不将完整集合标记通过。 |
| TST-102 | FDM-003～009、SCP-002、VAL-002 | 通用模块及后续目标模型的原生数值对照。 | TST-312 generation Passed, CHG-031; TST-313/334 exported CPU/CUDA float32/float64 subset Passed, CHG-032–034. Complete aircraft and other native-module comparisons remain outside this subset. |
| TST-103 | SIM-001–008, ENV-001–008, RL-003–005, SCP-013, VAL-003 | Batch, reset, random streams, termination semantics, and rollout compatibility. | Backend subset TST-309 and all 23 environment/PPO methods TST-339–346 Passed, CHG-044. |
| TST-104 | SIM-009, SCP-001, VAL-004 | Throughput and accelerator memory at declared simulation, sampling, and training workloads. | Generic zero-wrench benchmark TST-310 Passed on CPU/CUDA, CHG-044. Aircraft and training workloads remain Planned. |
| TST-105 | RL-001–008, APP-001/002, SCP-013, VAL-005 | Execute PPO in the native batched C172P tracking environment and compare held-out tracking metrics. | Pending user execution, TST-358. |
| TST-106 | RL-007/009, VAL-006 | Verify training-state continuation and match exported policy actions with the checkpoint actor. | Pending user execution, TST-358. |
| TST-107 | SCP-006～007、VAL-007 | 文档状态、模型来源及许可证人工审阅。 | 计划（待首版交付）。 |
| TST-108 | APP-003～007、FDM-010～013、VAL-008 | 后续机型与任务扩展、鲁棒性评估。 | 计划（脚本未实现）。 |
| TST-109 | SCP-014, BKE-001/003/008/010, ARC-009, VAL-010 | Independently install the backend, load a generic model, advance two rows, and partially reset. | Corrected probe Passed, 1/1, CHG-045. Both original failures are retained under CHG-044. |
| TST-110 | SCP-016、ARC-012、DEC-017 | 确认根环境、成员选择、可编辑来源及包入口；用户运行 docs/environment.md 中的导入检查，两个 __file__ 指向本仓库对应 src。 | 待用户运行导入检查；用户已报告依赖同步，本轮 uv lock/sync 成功构建并安装两个成员，不代表完整用例已通过。 |
| TST-111 | APP-010, ENV-013/014, ENV-005–007, VAL-003/005 | Compare JSBGym observation order, track error, STANDARD reward and the finite horizon through independent expectations and batched transitions. | Pending user execution, TST-356. Full reference-environment trajectory parity is outside the short powered trace. |
| TST-112 | BKE-012, SCP-002/017, FDM-008–010, VAL-002 | Verify the pinned airframe, engine and propeller XML and compare the short trace for the declared powered airborne profile. | Pending user execution, TST-347/354/357. |

功能验证进入具体实现时，将以上集合细化为可独立运行的用例和脚本位置；没有实际脚本时不得提供虚构运行命令。

## 架构人工审阅（CHG-003，按 CHG-004/005 修订）

以下用例仅供用户阅读 [架构草案](09-software-architecture.md) 时审阅，当前均未标记通过，不执行任何脚本。

| 用例编号 | 覆盖需求 | 人工审阅标准 | 当前状态 |
| --- | --- | --- | --- |
| TST-201 | ARC-001/003/005、SCP-003、ENV-009 | 模块职责、依赖方向、Scene/Entity 和配置/任务边界明确，首版范围可接受。 | 待用户审阅。 |
| TST-202 | ARC-002/003/008、FDM-008/009、SIM-001/004/005 | 模型/参数/状态/派生量/视图所有权明确，局部重置无重复状态来源。 | 待用户审阅。 |
| TST-203 | ARC-004/006、ENV-001/005～007、RL-004/005、SCP-013 | 物理子步、奖励/最终观测、指令、历史、自动重置和 rsl-rl 适配契约时序完整。 | 待用户审阅。 |
| TST-204 | ARC-005～008、SCP-008/009/013、RL-001 | 成熟能力复用及必要自研边界有理由，依赖分组简单，无默认精确版本绑定，训练依赖与 rsl-rl 适配目标一致。 | 待用户审阅。 |
| TST-205 | ARC-007、SCP-012 | 已列出实际读取的 mjlab 文件、参考背景、耦合证据、复用取舍及未决项。 | 待用户审阅。 |
| TST-206 | SCP-013、ENV-001、RL-001/011、ARC-006、DEC-014、VAL-009 | 人工审阅 README、需求、目录提案和验收计划，确认原生 PyTorch 批量环境、rsl-rl 薄适配层及其依赖和验收契约一致。 | 待用户审阅；范围决策已确认，文档一致性尚未由用户验收。 |
| TST-207 | SCP-014、ARC-009、BKE-001/010、DEC-015 | 人工审阅同仓双包、后端单向依赖、数据归属、资产引用及后续拆仓条件，确保旧单包结构已替换。 | 原则已确认，修订文档待用户审阅；未运行独立性测试。 |
| TST-208 | SCP-015、ARC-010、BKE-002～009、DEC-016 | 人工审阅训练优先功能清单、条件必需规则、复用方案与 requirement/test 映射；批量能力从首个实现开始。 | 原则已确认，具体功能清单待用户审阅；未运行功能测试。 |
| TST-209 | ARC-011、SCP-003/006/011/014/015、BKE-001/007 | 人工审阅 docs 目录树与实际 README 骨架：双包边界、物理资产/训练资产分离、源码/入口/工具/测试放置及编号映射清晰，未创建空实现或虚构可执行命令。 | 待用户审阅；未运行测试。 |
| TST-210 | SCP-009/016、ARC-012、DEC-017 | 人工审阅根/成员元数据、uv.lock、解释器及环境说明，确认虚拟根、统一环境、本地后端引用和兼容范围与锁文件区分。 | 待用户审阅；CHG-009 已启用成员打包并安装，未运行导入或功能测试。 |
| TST-211 | SCP-008/009/016、SIM-002、RL-001/003、ARC-012 | 人工审阅核心依赖归属、公共来源与必要下限，确认后端无训练框架依赖；导入检查仅验证包定位，Torch CPU/CUDA 及 rsl-rl 行为需单独验证。 | 待用户审阅；环境已同步，未运行功能测试。 |
| TST-212 | SCP-009/014/016、BKE-001、ARC-009/012 | 人工审阅成员 uv_build 声明、最小入口及锁文件 editable 来源，确认根仍虚拟，安装成功与功能通过分别记录。 | 待用户审阅；安装日志已记录于 CHG-009，导入检查待用户运行。 |
| TST-213 | SCP-017、BKE-011、DEC-018、SCP-002 | 人工审阅官方最新正式发布来源、基线 tag/完整提交、后端发行版本、锁文件和文档，确认版本对齐且功能覆盖单独声明；后续对照数据绑定该基线。 | 待用户审阅；已同步版本及可编辑安装，未运行导入或功能兼容性测试。 |
| TST-214 | APP-010、ENV-013/014、DEC-001/002/019/021 | 后续选择第 12 号案例时，审阅 C172/两项任务及 3 动作/11 观测等参考语义；不将案例参数当作通用后端约束。 | 来源已静态阅读，案例接入后置；无机型实现或运行结果。 |
| TST-215 | BKE-012、DEC-020、SCP-017 | 人工审阅第三方 origin/HEAD、正式 tag、模型文件/blob 与必要功能盘点，确认工作区保留原状、物理基线和任务参考分开记录。 | 静态记录已完成，待用户审阅；未执行基线或模型测试。 |
| TST-216 | SCP-018、SCP-011 | 人工审阅 commit 标题/正文为英语、提交范围与需求一致；Git 检查确认第三方克隆和本地环境未进入提交，提交后读取历史与工作区状态。 | CHG-037: requested English commit covers tested backend, requirements and evidence; unrelated jsblab files remain outside its scope. Resulting commit identity is recorded in Git history, separate from functional acceptance. |
| TST-217 | SCP-019、SCP-011/018 | 人工读取 Git 状态和分支指向，确认已创建并切换 develop，规则变更在 develop 提交，main 保持原提交，且无 codex/ 前缀；后续编辑/提交前确认分支。 | develop 已从 66fffbd 创建并切换；提交结果以 Git 历史为证据，不代表功能测试通过。 |
| TST-218 | SCP-011/013、ENV-001、RL-001/011、ARC-006、DEC-014、VAL-009 | 人工审阅 CHG-014 文档差异：说明直接围绕原生 PyTorch 环境和 rsl-rl 组织，清除历史候选接口及其排除说明，保留需求编号、JSBGym 参考来源和终止/截断/自动重置语义。 | 文档已修订，待用户审阅；未运行测试或项目逻辑。 |
| TST-219 | SCP-020、BKE-013/014、DEC-021、VAL-009 | 审阅通用后端无特定机型参数/固定动作或观测维数，当前契约、支持限制和模块/用例一致；第 12 号文档为后续案例，不能据此宣称各类飞机已可训练。 | 文档及代码已编写，待用户审阅；未执行项目逻辑。 |
| TST-220 | SCP-002/006/010/011/017/020、BKE-015、VAL-002/009 | 审阅参考源码固定完整提交、原生公共模块调用、无机型/训练热路径依赖、出处与单位、默认 ISA 保留及工具/数值验收边界。 | 静态说明与代码已交付，待用户审阅；未构建或执行。 |
| TST-221 | SCP-008～011/020、BKE-013/014/016～018、DEC-023、VAL-009 | 审阅命名布局、同阶段只读组件、当前质量参数与快照身份、物理单位、连续执行机构近似、力系移矩及成熟功能复用；无机型或隐式历史。 | CHG-019 代码和第 15 号文档已编写，待用户审阅。 |
| TST-222 | SCP-008～011/017/020、NUM-010、BKE-006/014/019、DEC-024、VAL-009 | 审阅三维表独立切片网格/夹紧、固定参数所有权、查询梯度、填充开销、严格 XML 维数/属性限制、正式源码与复用依据。 | CHG-021 代码与第 16 号文档已编写，待用户审阅。 |
| TST-223 | SCP-008–012/017/020, BKE-020–026, DEC-025, VAL-009 | Review explicit random/sampled lifecycle, rotor inertia/reaction, strict model/parameter/initial-state interfaces, reuse, original testing deferral and the separate status ledger. | Pending user review; declared CPU method coverage Passed, CHG-028. CHG-023 script delivery is reviewed under TST-224. |
| TST-224 | SCP-006/008–011, BKE-020–026, VAL-001/003/009/011 | Review test coverage, independent expectations/attribution, tolerances/resources, reporting and failed/targeted/full regression evidence. | Pending user review; CHG-024–028 failure/fix, targeted and complete CPU evidence archived. |
| TST-225 | SCP-006/008–011/017/020, BKE-027–029, FDM-012, DEC-026, VAL-009 | Review plane/NED/material-time conventions, penalty/contact/friction envelope, immutable configuration, current-CG lifecycle, mature reuse/reference blobs, independent expectations and user commands/resources. | Pending user review, CHG-026. No executable check is added for documentation review. |
| TST-226 | SCP-002/006/008–011/017/020, BKE-002/005/015, VAL-002/009 | Review CUDA/native workflow ordering, execution ownership, exact baseline, existing-tool reuse, outputs/resources, unchanged tolerances and limited reference scope. | Pending user review, CHG-029. Documentation-only; no new executable script. |
| TST-227 | SCP-006/008–011/017/020, BKE-030–032, FDM-010, DEC-027, VAL-009 | Review dry/gross convention, fixed-distribution co-moving mass flux, CG-label vs material velocity, stage lifecycle/rollback/identity, reserve/shortage/roundoff, source/reuse and independent test/resources. | Pending user review, CHG-035. Documentation-only review; no additional executable script. |

## 通用后端模块脚本（CHG-015）

用户已先后回传 51/64/94 项全部通过输出。下表原 51 项在 CHG-019 修改后均再次回归通过，见 [最新归档](test-results/2026-12-12-generic-backend-94-tests.md)（CHG-020）；不扩大为完整 JSBSim 或跨设备验收。CHG-021 公共数学导出与解析器修改后的回归另待执行。

| 用例 | 覆盖需求 | 脚本与有效验收范围 | 状态 |
| --- | --- | --- | --- |
| TST-301 | NUM-001、BKE-014、VAL-001/011 | `packages/jsbsim_torch/tests/test_units.py`：已知换算、温标、dtype 和非法维度。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-302 | NUM-002～004/008、BKE-014、VAL-001/011 | `test_rotations.py`：已知轴、组合、逆变换、风轴及退化四元数。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-303 | NUM-010、BKE-006/014、VAL-001/011 | `test_tables.py`：节点、双线性解析解、夹紧/单节点、非法网格。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-304 | FDM-001/002、FDM-010 属性子集、NUM-008、VAL-001/011 | `test_mass.py`：平行轴、完整惯量、偏心力矩、非法参数；不覆盖连续质量流。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-305 | FDM-003 子集、NUM-002/008、VAL-011 | `test_atmosphere.py`：干 ISA 参考点、分层连续、风速、低速和包线；非原生全设置对照。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-306 | FDM-008/009 子集、NUM-010、BKE-006/014、VAL-011 | `test_expressions.py`：通用函数/表、依赖、非法配置和定义域；不覆盖整机 XML。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-307 | FDM-006 子集、BKE-014、VAL-011 | `test_controls.py`：非对称映射、一阶导数/限速、正分段行程；不覆盖完整 FCS。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-308 | FDM-004/005 子集、NUM-002、BKE-014、VAL-011 | `test_aerodynamics_propeller.py`：气动系数轴/移矩、规定转速推力、功率、反扭矩和陀螺项。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-309 | NUM-005～008、FDM-001/002、SIM-001～008 确定性子集/011、BKE-002/003/005/013/014、VAL-001/003/011 | `test_simulation.py`：解析弹道/旋转、RK4 收敛、显式系统阶段、批次、重置、故障、快照、边界写入；无随机系统或 RL 验证。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-310 | SIM-009, SCP-001, VAL-004 | `packages/jsbsim_torch/tools/benchmark.py` records zero-wrench throughput, half-batch reset, CUDA memory, and hardware. | Passed on CPU and CUDA with zero faulty rows, CHG-044. |

## 通用原生模块对照（CHG-017）

Commands, sources, resources, tolerances and outputs are in [contract 14](14-native-module-reference.md) and [workflow 20](20-cuda-native-verification.md). TST-311/314 Passed on CPU/CUDA, CHG-028/031. Native generation TST-312 Passed, CHG-031; TST-313/334 all four CPU/CUDA float32/float64 cells each Passed all 12 metrics, CHG-032–034. Synthetic format tests remain separate from native data/evidence.

| 用例 | 覆盖需求 | 脚本及验收 | 状态 |
| --- | --- | --- | --- |
| TST-311 | FDM-003、NUM-001/008、BKE-014 | `tests/test_atmosphere_profiles.py`：默认保留、原生常数/温度节点、热力学关系和包线，4 项。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-312 | SCP-002/017/020、BKE-015 | `tools/export_reference.py`、`tools/native_reference/`：固定 commit、C++ 原生模块、无飞机、出处/构建日志。成功导出不代表数值比较通过。 | Passed generation after protected-constant fix, CHG-031. Successful helper build/export, final data and build log archived. Earlier failure retained in CHG-030. |
| TST-313 | NUM-001～004/010、FDM-001/003/009 子集、BKE-015、VAL-002 | `validation/reference.py`：读取非空完整原生数据，按 SI、坐标和明确假设比较 12 项指标，保存环境、误差、失败索引和源码/数据摘要。 | Passed all four CPU/CUDA float32/float64 cells: 12/12 metrics each, zero failed/nonfinite elements, CHG-032–034. Limited to the declared native cases/hardware. |
| TST-314 | SCP-006/011、BKE-015 | `tests/test_reference_validation.py`：9 项格式/出处/基线/非有限与超差拒绝测试，不执行原生生成器。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |

## 通用组件组合（CHG-019）

契约、来源和复用见 [15-generic-composition.md](15-generic-composition.md)，命令/资源见 [测试说明](../packages/jsbsim_torch/tests/README.md)。下列新增 30 项及完整 94 项回归已由用户运行通过（CHG-020），历史证据保留。

| 用例 | 覆盖需求 | 脚本与有效验收范围 | 状态 |
| --- | --- | --- | --- |
| TST-315 | BKE-013/014/016、NUM-005～008、FDM-001、SIM-001～005/007/011、VAL-001/003/011 | `test_composition.py`，13 项：命名布局/契约、闭式耦合解、float32、组合顺序、故障隔离/局部重置、快照重放和布局拒绝、当前质量/CG 更新与恢复。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-316 | BKE-014/016/018、FDM-006、SIM-004/005/011、VAL-001/003/011 | `test_actuator_bank.py`，7 项：异构一阶参数、限幅/越界恢复、所有权、非法/非有限输入、闭式阶跃和局部重置；不覆盖原生离散执行机构全链。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-317 | BKE-014/017、NUM-002/008、FDM-001/005/008 子集、VAL-001/011 | `test_effectors.py`，10 项：已知合力/移矩/力偶、任意方向、两种精度、每环境几何、有符号自由矩、物理分配矩阵、所有权及异常输入；无分配求解器或推进包线验收。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |

## 通用三维查表（CHG-021）

来源、算法/网格边界、命令及资源见 [16-three-dimensional-tables.md](16-three-dimensional-tables.md) 和 [测试说明](../packages/jsbsim_torch/tests/README.md)。新增 22 项与共享代码修改后完整 116 项回归均未执行；原生参考工具未新增三维数据。

| 用例 | 覆盖需求 | 脚本与有效验收范围 | 状态 |
| --- | --- | --- | --- |
| TST-318 | NUM-007/008/010、BKE-014/019、SIM-001～004/007/008 子集、VAL-001/011 | `test_tables_3d.py`，12 项：已知三线性多项式、非均匀/独立切片网格、逐片夹紧、广播/标量、单节点、非有限、查询梯度、float32、参数所有权及单/批一致；无原生或性能证据。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-319 | NUM-007/008/010、FDM-008/009、BKE-006/014/019、SIM-001/004/005/007/011 子集、VAL-001/003/011 | `test_expressions_3d.py`，10 项：严格三维 XML、lookup 顺序、负号/依赖、不同网格、两种精度/梯度、缺失/非法数据、来源报告与通用批量仿真/重置/重放；不覆盖整机 XML。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |

## Generic feature verification scripts (CHG-022/023)

CHG-024/025 user evidence records the original failed full run and corrected targeted pass. CHG-028 now verifies all these groups and the contact increment together in a complete successful 214-method CPU run. Preserve earlier records as history; the user remains the execution owner.

| Test | Requirements | Planned acceptance | Status |
| --- | --- | --- | --- |
| TST-320 | BKE-020, SIM-005/006/011 | test_random_streams.py, 8 methods: known answers/scalar oracle, identity/stream/episode/counter, reset/reorder, moments and invalid inputs. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-321 | BKE-021, FDM-003/011 | test_wind.py, 7 methods: steady/shear/cosine, OU moments/initialization, diagnostics and float32. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-322 | BKE-022, NUM-002/004/008, FDM-004/005 | test_auxiliary.py, 6 methods: point flow/frames, Mach/rates, pure reads and invalid inputs. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-323 | BKE-023, FDM-001/002/005/013 | test_shaft.py, 8 methods: torque/load, arbitrary axes/spin, carrier inertia, integrated momentum/work and envelope. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-324 | BKE-024, FDM-006/009 | test_systems.py, 10 methods: analytical state-space/discrete conversion, PID, delay, deadband/hysteresis. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-325 | BKE-024, NUM-005/006, SIM-004/005/007/011 | test_sampled_simulation.py, 8 methods: timing/hold, pre-update reads, rollback, reset/replay and schedule identity. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-326 | BKE-025, FDM-008, SIM-004/005/007/011 | test_parameters.py, 6 methods: candidate validation/atomic rejection, reset boundary, row isolation and live references. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-327 | BKE-020–025, FDM-008/009, SIM-001–008/011 | test_model_assembly.py, 13 methods: all factories, function/parameter bindings, independent builds, episodes and combined checkpoints. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-328 | BKE-026, FDM-007, BKE-008 | test_initialization.py, 8 methods: offline provenance/digests, units/frames/attitude/identity, broadcast and named history. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-329 | SCP-006/010/011, VAL-009/011, BKE-020–029 | tools/verify_generic.py: full/selected discovery, actual execution, explicit device, strict status/logs, environment/source records and source-change detection. No separate unittest method is counted. | Complete CPU discovery/success/artifacts evidenced, CHG-028; earlier failure/selected success retained under CHG-024/025/027. Other runner/device/infrastructure branches remain pending. |

## Ground contact verification (CHG-026)

The user executed all 24 methods successfully on CPU, CHG-027, then all 214 methods together, CHG-028. No assistant imports, tests, simulations or benchmarks were run. [Contract 19](19-generic-ground-contact.md) specifies formulas, independent analytical/energy expectations, tolerances, supported envelope, commands/resources and output locations. Full shared-package CPU regression Passed. This does not accept complete native landing gear or arbitrary stable contact parameters.

| Test | Requirements | Planned acceptance | Status |
| --- | --- | --- | --- |
| TST-330 | BKE-027, NUM-002/004/008, FDM-008/012, SIM-001/004/011 | test_terrain.py, 6 methods: signed/sloped/translating planes, per-row times/heights, copied configuration/owned readouts, invalid query isolation, float32 and structural checks. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-331 | BKE-028, NUM-002–005/007/008, FDM-001/002/012, SIM-001/004/011 | test_contact.py, 9 methods: unilateral compression/rebound, friction work/bound, slopes, moving material, rotational flow, CG/datum/frame transforms, row diagnostics, ownership, float32/batch and invalid parameters. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-332 | BKE-029, BKE-025, FDM-001/002/008/012, NUM-005–008, SIM-001–008/011, VAL-001/003/011 | test_contact_simulation.py, 9 methods: static support, exact loaded oscillator/refinement, drop energy/refinement, translating support, separated ballistic path, partial reset/checkpoint/batch, current CG, fault quarantine and strict config identity. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |

## CUDA/native stage (CHG-029)

These acceptance items reuse existing scripts and add no unittest methods. CHG-029 originally contained 214 methods; current full discovery is 245. Commands, order, fixed scope, per-cell criteria/resources and evidence retention are in [workflow 20](20-cuda-native-verification.md) and [fuel contract 21](21-fuel-and-variable-mass.md). Native export TST-312 and comparison TST-313 remain independent from unit-test passes and from each other.

| Test | Requirements | Acceptance / existing tools | Status |
| --- | --- | --- | --- |
| TST-333 | BKE-002/005/030–032, NUM-001–008/010, declared FDM/SIM subsets, VAL-001/003/011, SCP-006/010/011 | verify_generic.py --device cuda:0: all current 245 methods completed with no failure/error/skip/expected failure/unexpected success, passed status, unchanged sources and actual CUDA; retain log/report/device metadata. | Passed: 245/245 on cuda:0 / NVIDIA GeForce RTX 3060, CHG-037; unchanged recorded sources match CPU and current files. Historical CHG-031 evidence retained. |
| TST-334 | BKE-015, NUM-001–004/010, FDM-001/003/009 subsets, VAL-002, SCP-002/006/010/011/017 | Existing native exporter and validation.reference; one fixed attributed dataset, 12 metrics independently passing for CPU/CUDA x float32/float64, matched reference digest and explicit device/dtype. Native generation prerequisite is TST-312; individual numerical comparisons are TST-313. | Passed: 4/4 cells, 12/12 metrics each. Float64 CHG-032/033, float32 CHG-034; common reference/backend digests and original tolerances. |

TST-329's fuel selectors and full CPU/CUDA discovery/reporting are evidenced by CHG-036/037. TST-313/334's post-fuel constant-mass native regression Passed in all four device/precision cells, CHG-044. Earlier native passes retain their recorded source scope. Native comparison coverage here is the exported constant-mass subset.

## Fuel and variable-mass verification (CHG-035)

All 31 methods Passed on CPU and within full 245-method CPU/CUDA regressions, CHG-036/037. Generic selection contains 129 methods in sixteen files. The user executed verification; no assistant imports/tests/simulations/benchmarks were run. Contract 21 defines fixed-distribution co-moving-removal assumptions, capacity/reserve, dry/gross semantics, equations and tolerances. Declared device coverage does not accept complete FDM-010 or native FGTank equivalence.

| Test | Requirements | Planned acceptance | Status |
| --- | --- | --- | --- |
| TST-335 | BKE-030, FDM-008/010, NUM-007/008, SIM-001/004/011 | test_fuel.py, 8 methods: rate/availability/reserve/shortage, refill mass accounting, numeric projection budget, ownership, invalid rows/materials/metadata, dtype and batch. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-336 | BKE-031, FDM-001/002/010, NUM-002–008, SIM-001/004/011, VAL-001/003 | test_dynamic_mass.py, 7 methods: analytical gross properties/rates, intrinsic inertia/finite differences, open-system linear/angular momentum flux, CG kinematics, exact no-flow reduction, diagnostics/datum/dtype/batch. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-337 | BKE-032, BKE-013/016, FDM-001/002/010, NUM-005–008, SIM-001–008/011, VAL-001/003/011 | test_fuel_simulation.py, 9 methods: fixed-datum CG motion, logarithmic variable-mass force/torque, depletion, per-physics demand, rollback, partial reset/replay, invalid state/checkpoint transactions and owned gross/base/rate readouts. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-338 | BKE-025/026/030–032, FDM-007/008/010, NUM-002/007/008, SIM-001/004/005/007/011 | test_fuel_assembly.py, 7 methods: dry/gross initial values/current-CG loads, per-row contents/environment velocities, fuel/mass/function signals, combined checkpoints/identity, explicit initial state, schema rejection and float32 batch. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |

## Initial jsblab environment port (CHG-038)

[Contract 22](22-jsblab-environment.md) records the copied source blobs, command,
CPU resource estimate, and output location. The current tests use a synthetic
model through the public runtime API.

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-228 | SCP-006/008/011/012/014/020, ARC-005/007/011, VAL-009 | Review mjlab copy provenance, license notices and package metadata, dependency direction and requirement coverage. | Passed static review, CHG-045. |
| TST-339 | ENV-001–007/011, SIM-001/004–008, ARC-004/005, VAL-003 | Five native tests cover analytical held-action motion, reward sums, mixed endings and finite horizons, final observations, isolated resets/faults, and action validation. | Passed on CPU, 5/5, CHG-040. |
| TST-340 | ENV-001/005/006, RL-001/003/004/011, SCP-013, ARC-006, VAL-003 | Two tests cover public VecEnv metadata, group layout, done/timeout/final observations, and held observations copied by rsl-rl rollout storage. | Passed on CPU, 2/2, CHG-040. |

The synthetic RL-005 value-target checks now use TST-345. C172 training
acceptance TST-105 remains part of Milestone 2.

CHG-039: the first invocation **Failed during discovery** because the relative
start directory was resolved from `thirdparty/`. Zero methods ran.
[Original traceback](test-results/2026-12-12-jsblab-env-discovery-failed.log).

CHG-040: the user ran the corrected command. **All seven methods Passed** on
CPU in 0.078 s of unittest time, with zero failures, errors, or skips.
[CPU test log](test-results/2026-12-12-jsblab-env-cpu.log).

## Milestone 1 action and reset composition (CHG-041)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-229 | SCP-020/021, VAL-009/010/011, DEC-028 | Review generic milestone boundaries, C172P demonstration scope, source-copy records, and traceability. | Passed static review, CHG-045. |
| TST-341 | ENV-001/002/007, RL-003, ARC-004/005, VAL-003 | Three methods for named/vector control order and units, fixed channels, clipping, held commands, row history, invalid mappings, and nonfinite input handling. | Passed on CPU, 3/3, CHG-044. |
| TST-342 | ENV-006–009, SIM-004–006/011, ARC-004/005, VAL-003/011 | Three methods for stable random resets across row order and reset modes, explicit state precedence, owned defaults, and invalid-candidate isolation. | Passed on CPU, 3/3, CHG-044. |

The TST-339/340 CHG-040 evidence is historical. The updated source regression Passed in CHG-044.

## Milestone 1 observation processing (CHG-042)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-343 | SCP-012/021, ENV-003/006/007/010, RL-003/004/010, ARC-004–006, VAL-003 | Three tests cover fixed-lag history with analytical samples, cache stability and wraparound, row-local manual and automatic backfill, ownership of final snapshots, and fault detection despite delay. | Passed on CPU, 3/3, CHG-044. |
| TST-344 | SCP-008/021, ENV-003/007/008/010, SIM-006, RL-006, VAL-003 | Three tests cover uniform and Gaussian replay by identity, physics tick and episode, corruption disabled for evaluation, processing order, and invalid configurations. | Passed on CPU, 3/3, CHG-044. |

TST-339–344 contribute 19 of the 23 methods in the
[Milestone 1 CPU command](23-generic-milestone.md#user-run-verification).

## Milestone 1 acceptance suite (CHG-043)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-345 | ENV-005/006, RL-003–005/010, ARC-006, VAL-003 | Three tests verify numerical targets for true ends, timeouts, and continuing rows, reject missing final observations for timeouts, and preserve the GRU critic state of continuing rows. | Passed on CPU, 3/3, CHG-044. |
| TST-346 | SCP-013/021, RL-001/002/003, ARC-006, VAL-003/005 | One synthetic batch completes a public rsl-rl runner update and changes finite actor parameters. | Passed on CPU, 1/1, CHG-044. |
| TST-109 | SCP-014, BKE-001/003/008/010, ARC-009, VAL-010 | Verify the independently installed wheel and absence of jsblab and rsl-rl, load the generic JSON model, step two rows, and partially reset. | Corrected probe Passed, 1/1, CHG-045. |
| TST-310 | SIM-009, SCP-001, VAL-004 | CPU and CUDA modes record the declared zero-wrench benchmark and verify zero faulted rows. | Passed on CPU and CUDA, CHG-044. |
| TST-313/334 | BKE-015, SCP-002/021, VAL-002 | Both CPU and CUDA modes compare float32 and float64 to the shared archived JSBSim reference. All 12 metrics must pass per cell. | Passed all 4 cells, 12/12 metrics each, CHG-044. Historical passes retained. |

The [acceptance suite](23-generic-milestone.md#user-run-verification) also
runs the 245-method backend regression on CPU and CUDA and the 23-method
environment/PPO suite on CPU. The suite outcomes and TST-228/229 review
findings are recorded in the [closure evidence](test-results/2026-12-12-milestone1.md).

## Milestone 2 aircraft asset ownership (CHG-046)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-230 | SCP-007/012/014/021, FDM-007–009, ARC-011, BKE-012 | Review the documented mjlab reference, jsblab's ownership and selection of aircraft XML, and the standalone backend's caller-supplied model interface. TST-112 covers real XML loading and baseline provenance. | Pending user review. Manual review. |

## Milestone 2 aircraft XML source loading (CHG-047)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-347 | SCP-002/007/008/014/017/021, BKE-006/012, FDM-005/008/009, ARC-011, VAL-002/009 | Six methods verify local engine override order, reused sources, missing and invalid files, unsupported includes, and exact C172P/engine/propeller baseline provenance. | Passed on CPU, 6/6, CHG-056. |

See the [XML source-loading contract](23-generic-milestone.md#xml-source-loading)
for the command and expected resources. TST-112 remains the complete model
and dependency acceptance for the C172P case.

## Milestone 2 SI airframe data (CHG-048)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-348 | SCP-002/008/014/017/021, NUM-001/002, FDM-002/004/008–010, BKE-012/025/030–032, APP-010, VAL-001/002/009 | Five tests check SI geometry and FRD conversion, both inertia cross-product conventions, cold dry and gross properties, per-row liquid fuel contents, unsupported data, and the C172P baseline geometry and mass. | Passed on CPU, 5/5, CHG-056. |

TST-347/348 run together using the [XML command](23-generic-milestone.md#xml-source-loading).

## Milestone 2 bundled JSBSim XML snapshot (CHG-049)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-349 | SCP-006/007/011/014/017/021, FDM-008/009, ARC-011, BKE-012, VAL-009 | Historical initial import: both asset roots matched the v1.3.3 tagged Git blobs for 223 aircraft XML, 92 engine XML, 30 system XML, and 15 attribution or reference files, with matching 360-entry manifests. CHG-083 removes fixed manifests and treats later asset edits as allowed input changes. | Historical Passed static inventory/file verification, CHG-049. It is not an ongoing asset-immutability requirement. |

See the [snapshot inventory and provenance](23-generic-milestone.md#bundled-jsbsim-xml-snapshot).

## Shared aircraft catalog (CHG-050)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-350 | SCP-002/007/008/014/017/021, FDM-008/009, BKE-012, ARC-011, VAL-009 | Historical catalog checks included shared loading, unknown-ID errors and rejection of an unregistered resolved path. CHG-083 supersedes fixed-byte/path-list rejection with editable loading and current XML reference resolution under TST-395; external-root and SI checks remain. | Historical Passed on CPU, 3/3, CHG-056. Revised editable-asset regression Passed under TST-395 (CHG-092). |

The [catalog acceptance command](23-generic-milestone.md#xml-source-loading)
runs TST-347/348/350 alongside the fixed-pitch propeller tests in TST-351.

## Aircraft examples and framework reuse (CHG-051)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-231 | SCP-008/011/020–022, ARC-005/011, VAL-009 | Review that aircraft examples exercise shared model loading, simulation, and task composition. Model and task variations are configuration data. Framework extensions document a reusable capability and its verification. | Pending user review. Manual review. |

## mjlab functionality reuse review (CHG-059)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-233 | SCP-008/011/012/013/014/022/023, ENV-001/003/005–007, RL-001/006–009/011, ARC-005/006/011 | Manually compare the eight source-pair findings in contract 24 with the copied-source map and exceptions in contract 25. Review actual retained functionality/configuration/lifecycle, license/provenance, and the requirement for each backend adaptation. CLI name matching and numerical passes alone are insufficient. No executable test is added for this manual review. | Planned. CHG-060 implementation prepared; pending user manual review. Runtime checks are separately Pending user execution. |

## Get started documentation review (CHG-057)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-232 | SCP-006/011/013/016/021–023, RL-001/006/007/009 | Manually review the additive root README Get started section, documentation navigation and English usage guide. Preserve existing README content. Check CLI arguments and output names against the training/inference source, separate workflow examples from convergence claims, and describe device selection, output-directory rules and training-state resume. No executable test is added for this manual review. | Planned. Pending user manual review; examples have not been executed for this documentation change. CHG-058 aligns examples to the mjlab-style CLI; executable checks are TST-359, runtime acceptance TST-357/358. |

## Milestone 2 fixed-pitch propeller XML and loads (CHG-052)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-351 | SCP-002/008/014/017/021/022, NUM-001/002/010, FDM-005/008/009, BKE-012/023/025, ARC-011, VAL-001/002/009 | Five methods check original C172P thrust and power curves with Mach correction, an independent yawed mount and P-factor moment, row-local sound-speed validation through the shaft, signed induced flow, and rejection of unsupported pitch, gearing, and tables. | Passed on CPU, 5/5, CHG-056. |

The [contract](23-generic-milestone.md#fixed-pitch-propeller-loads) gives the
19-method XML suite and the 26-method backend regression command. The
targeted TST-308/323/327 modules Passed as part of the 245-method CPU run in CHG-056.

## Milestone 2 powered flight, task, and policy acceptance (CHG-053–055)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-352 | FDM-005/008/009, NUM-001/010, BKE-012/023, VAL-001/002 | Four methods exercise C172P SI shaft power and fuel, C172R default fuel calibration, throttle, mixture, partial delivery, invalid air rows, and invalid feed declarations. | Passed on CPU, 4/4, CHG-056. |
| TST-353 | FDM-005/010, SIM-004/005/011, BKE-030–032, VAL-001/003 | A routed multi-engine oracle checks same-priority redistribution, reserve, engine order, per-row starvation, and fuel conservation. | Passed on CPU, 1/1, CHG-056. |
| TST-354 | FDM-002/005/007–010, SIM-004/005/007/011, BKE-012/023/031/032, VAL-001/002/003 | Three C172P batch methods check thrust and shaft response, fuel use and changing gross mass, depletion, dry and single-tank rows, float32, saved-state replay, and indexed reset. | Historical corrected CPU rerun Passed, 3/3 within the 31-method run, recorded CHG-066. First CHG-056 failure remains preserved. Test-file hash matched at CHG-066; CHG-068 later formats source and the dependency snapshot differs. No new runtime run is claimed. |
| TST-355 | FDM-004/006/009, NUM-001/002/010, BKE-012/019, VAL-001/002 | Verify source FCS clipping, asymmetric surface maps, and a declared fixed flap detent. TST-356 exercises the assembled aerodynamic graph. | Passed on CPU, 1/1, CHG-056. |
| TST-356 | APP-010, ENV-003/005–007/013/014, VAL-003, TST-111 | Three methods exercise the 11 reference observation fields, angle branch cuts, STANDARD rewards, C172P transition, finite horizon and final observations, and selective reproducible random-turn initialization. | Passed on CPU, 3/3, CHG-056. |
| TST-357 | SCP-002/017, FDM-002–010, BKE-012, VAL-002/009, TST-102/112 | Generate the short trace with the pinned native JSBSim C++ exporter, verify XML identities, compare trajectory metrics and fuel burn, and record native engine power and thrust. | Historical short open-loop C172P subset Passed, six criteria, recorded CHG-066. No new comparison was run; broader/current full-pipeline acceptance is separate. |
| TST-358 | SCP-013/021, RL-001–009, APP-001/002/010, VAL-005/006, TST-105/106 | PPO updates finite actor parameters, the checkpoint can resume training, TorchScript agrees with the actor, and standalone evaluation records two matched rollouts. Full mode enforces tracking improvement over zero-action on a held-out seed with zero physics faults. | CHG-071: CUDA training, checkpoint/export rollout, both held-out baseline gates and one-update continuation Passed for the reviewed configuration. Aggregate export agreement is observed; current per-action equality and parameter/counter assertions were not exercised by these reports. Historical CHG-061 CPU smoke and Failed source guard remain unchanged. |

Run the [unified acceptance entry](23-generic-milestone.md#unified-milestone-2-acceptance)
after completing development.

## mjlab training CLI conventions (CHG-058)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-359 | SCP-008/011/012/016/023, RL-001/007, VAL-009 | Three CHG-060 methods replace the earlier argparse checks: real tyro parsing, copied task/agent configuration isolation, namespace independence, copied launch timestamp, checkpoint regex ordering and collision rejection before environment construction. Source is `tests/integration/test_train_cli.py`; TST-362 shares the registry/resolver coverage. | Passed on CPU under CHG-061; overall source-consistency guard Failed. |

[Targeted command, resources and output locations](../tests/integration/README.md#training-argument-and-directory-checks).
TST-358 must also exercise the changed timestamped training, inference and
resume workflow through the unified smoke entry. Earlier physics pass
records remain evidence for their recorded source revision only.

## Copied mjlab flight binding acceptance (CHG-060)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-360 | SCP-008/013/014/023, ENV-001/002/005–008/011/013/014, SIM-004–006/011, RL-003/004/007, VAL-003 | Ten native/VecEnv methods in `packages/jsblab/tests/test_env.py`: analytic control-clock trajectory, final snapshots, manual/partial reset, fault quarantine, finite horizon/dtype boundary, keyed reset and timer behavior, explicit owned reset state, copied reward scaling/log keys, old-command reward versus next-command observation ordering, and VecEnv mapping. | Passed on CPU under CHG-061; overall source-consistency guard Failed. |
| TST-361 | SCP-008/023, ENV-003/006/007/010, SIM-006, RL-004/006, VAL-003 | Four observation methods check copied circular-buffer ownership/backfill, copied delay/history configuration and selected-row reset, keyed uniform/Gaussian corruption replay, and current numerical faults before clip/delay. | Passed on CPU under CHG-061; overall source-consistency guard Failed. |
| TST-362 | SCP-008/011/012/016/022/023, ARC-005/006/011/012, RL-001/006/007 | The three TST-359 typed CLI/registry/resolver methods also check the actual copied configuration and no imported mjlab/MuJoCo/Warp dependency in a fresh test process. Manual source/provenance review remains TST-233. | Passed on CPU under CHG-061; overall source-consistency guard Failed. |
| TST-363 | SCP-013/021–023, RL-001–009, APP-010, VAL-003/005/006/009 | One `test_ported_training.py` workflow executes two real flight PPO updates, verifies parameter change, normal event logs, periodic checkpoints/config records, deterministic actor/export equality, checkpoint/export play, wrong-task rejection and one resumed update with common-counter/iteration checks. The full Milestone 2 report gate compares matched policy/zero rollouts and requires no faults and declared tracking improvement. | CPU smoke workflow Passed, 1/1, CHG-061; historical overall source guard Failed. CHG-071: both CUDA full-horizon tracking gates and short continuation workflow Passed. This is not a rerun of the CPU assertion suite or source guard. |

The environment entry totals 18 methods: TST-360 (10), TST-361 (4), and
the retained numerical TST-345 (3) / synthetic-update TST-346 (1).
Those four retained checks Passed again with the new fixture under CHG-061.
Core adds three CLI and four TST-355/356 methods, totaling 25. Smoke adds
TST-363, totaling 26. These functional groups Passed under CHG-061, including
current TST-355/356 task assembly; the source-consistency guard Failed. No earlier numerical pass is
reclassified as a failed result merely because the implementation changed.

[Scripts, resources and evidence locations](../tests/integration/README.md#copied-mjlab-flight-port).
Dependency lock resolution is metadata maintenance, not runtime acceptance.

## User-run port smoke result (CHG-061)

The later CHG-062 cleanup has its own review and regression boundary below;
the archived CHG-061 outcome is unchanged.

TST-345/346/355/356/359–362 and the CPU smoke portion of TST-358/363 Passed
in `smoke.ryBGSH`. The enclosing shell run Failed because before/after source
manifests differ by nine removed, inactive robot files. This does not change
the 26 successful functional results. [Original logs, manifests, JSON metrics
and next-run boundary](test-results/2026-12-13-mjlab-port-smoke.md).
The clean whole-run guard is Pending user execution. TST-233 remains Planned
manual review, and the full baseline-improvement portion of TST-358/363 is
Pending user execution. The assistant performed no runtime verification.

## Milestone 2 first unified run and test correction (CHG-056)

The user ran full mode on 2026-12-13. Run `full.wrI4Bd` stopped after
`piston-aircraft/cpu.lZi0t9`. The CPU backend ran 245/245 methods, with
zero failures, errors, or skips, in 18.48 seconds. The aircraft integration
ran 31 methods in 2.574 seconds, with 30 successful methods and one
`AttributeError` in `test_c172p_power_fuel_and_thrust_couple_in_one_batch`.
The test accessed the gross-mass accessor as an attribute before stepping.
The run recorded identical before and after source manifests.
[Backend report](../outputs/piston-aircraft/cpu.lZi0t9/backend-regression/summary.json).
[Aircraft log](../outputs/piston-aircraft/cpu.lZi0t9/aircraft-integration.log).

CHG-056 calls `mass_properties()` for both snapshots and uses a 2e-12 kg
absolute tolerance for the mass balance. At CHG-056, corrected TST-354 was Pending
user execution; CHG-066 records the existing successful corrected rerun in the
[progress review](test-results/2026-12-13-progress-review.md). The first run did not reach the environment regression,
native build and trace, or training, inference and resume stages.

## Upstream content cleanup (CHG-062)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-364 | SCP-008/011/012/014/022/023, ARC-005/006, RL-001 | Manually review contract 26 and the 32-file deletion manifest: only unrelated robot examples/templates/presets/demos are removed; components with plausible flight uses, native aircraft data, licenses and historical evidence remain. Review task discovery, removed tool aliases/spawn UI and unchanged minimal dependency declarations. No executable file-inventory test is added. | Planned; pending user manual review. |
| TST-359/362/363 regression | SCP-013/014/022/023, RL-001–009, VAL-003/005/006/009 | Run the existing 26-method port smoke on the cleanup snapshot to verify discovery, CLI, environment/task assembly, PPO, continuation/export and unchanged-source guard. | Pending user execution. Earlier CHG-061 functional passes do not accept the cleanup revision. |

User command: `bash tests/integration/verify_mjlab_port.sh smoke`.
Planning estimate: 1–5 minutes, CPU, roughly up to 3 GiB RAM, no GPU;
logs, source manifests and `status.tsv` under `outputs/mjlab-port/smoke.XXXXXX/`.
Do not change source while the command runs. The assistant did not execute
tests, imports, training, numerical comparisons or benchmarks for CHG-062.

## Robot specialization and test-scope review (CHG-063)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-365 | SCP-008/011/012/014/022/023, ARC-005/006, RL-001, VAL-009 | Manually review contract 26, the additional 23-file manifest and selected pre-edit hashes. Review removed locomotion/imitation tasks/evaluator, muscle/tendon/IK/tactile specialization, six stair/footstep terrain classes and matching exports/presets/UI references. Retained control/motor, generic terrain and sensing code must have concrete future flight uses. Confirm the project tests exercise native flight physics/environments rather than deleted robot tasks; keep reference checkouts and historical evidence. | Planned; pending user manual review. |
| TST-359/362/363 regression | SCP-013/014/022/023, RL-001–009, VAL-003/005/006/009 | Existing 26-method CPU port smoke verifies flight discovery, environment/task assembly, PPO, continuation/export and source guard after the second cleanup. The retained reference modules are not claimed as flight runtime capabilities. | Pending user execution for CHG-063. |

Use `bash tests/integration/verify_mjlab_port.sh smoke`: estimated 1–5 minutes,
CPU, up to roughly 3 GiB RAM, no GPU; evidence under
`outputs/mjlab-port/smoke.XXXXXX/`. Do not modify source during execution.
The assistant performed file/reference inspection only; no test, project import,
training or numerical comparison was executed. No new executable test is added.

## Copied terrain removal and native contact preservation (CHG-064)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-366 | SCP-008/011/012/014/022/023, ARC-005/006, BKE-027–029, VAL-009 | Manually review the nine-file deletion manifest and removed terrain randomization/flat-patch callbacks. No source import/entry point uses `jsblab.terrains` or the removed visualizer. Independent height/raycast sensors, native ground/contact implementation/tests/tools, licenses, upstream references and historical evidence remain. Review contract 26 and package dependency declarations. | Planned; pending user manual review. |
| TST-359/362 core regression | SCP-013/014/022/023, RL-001, VAL-003/009 | Existing `verify_mjlab_port.sh core`: 25 environment/PPO, CLI/registry and flight task methods, plus unchanged-source guard. | Pending user execution for CHG-064. |
| TST-330–332 contact regression | BKE-027–029, SIM-004–006, VAL-003/011 | Existing `verify_generic.py --module terrain contact contact_simulation`: 24 native plane/contact/assembly methods. Preserve their original expectations and tolerances. | Pending user execution for CHG-064; previous native contact results retain their historical scope. |

[Exact commands, purposes, resource estimates and output locations](26-upstream-content-cleanup.md#user-run-terrain-removal-verification-chg-064).
The assistant did not run project logic or tests. Source/dependency inspection,
shell syntax and byte-hash comparisons are static maintenance checks only.

## README training and continuation recipes (CHG-065)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-367 | SCP-006/008/011/013/016/021–023, RL-001/006/007/009, VAL-005/006/009 | Manually review the English README: quick CPU workflow and larger single-GPU training have distinct purposes and budgets, each with training/inference/resume commands. Task IDs, typed flags, paths and checkpoint numbers match current source. Explain additional-update resume semantics, fresh episodes, source-run selection, model/task identity and export layout. Label resource values as estimates and separate training from convergence/milestone acceptance. No executable test is added for this documentation change. | Planned; pending user manual review. |

Review targets: [quick CPU workflow](../docs/get-started.md#train),
[Milestone 2 single-GPU training](../docs/tasks/Jsblab-Heading-C172P.md#milestone-2-training-single-cuda-gpu)
and [run outputs/task selection](../docs/get-started.md#train).
The assistant inspected source files only and did not execute these examples,
project imports, tests, training or numerical checks. Existing runtime acceptance
items retain their original scope and status.

## Post-cleanup progress and optional import boundary (CHG-066)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-368 | SCP-006/008–014/022/023, ENV-001/003/005–008, RL-001/006/007/009, VAL-003/005/006/009 | Manually reconcile contract 26's post-terrain inventory, retained pure functions/manager lifecycle, explicit user choice to keep optional bindings, lazy export map, project defaults and attribution. Review current source manifest and historical/current report scope, preserving failed/incomplete records. | Planned; pending user manual review. Documentation/source inspection is not runtime acceptance. |
| TST-369 | SCP-008/009/013/014/023, ENV-003, ARC-005/006, VAL-003/009 | Plan isolated-process checks that shared sensor/viewer bases and configuration import without loading optional MuJoCo/Warp/Viser bindings; lazy implementation names resolve on demand, cache correctly, and unknown attributes raise AttributeError. Validate actual optional implementations only in a suitable optional-dependency environment, with scope recorded separately. | Planned; script not implemented or executed. No dependency additions or executable tests are introduced by CHG-066. |
| TST-359–363 current regression | SCP-013/014/022/023, ENV-001–008, RL-001–009, VAL-003/005/006/009 | Existing current port core/smoke, source guard and flight workflow checks after source cleanup. Historical passes remain evidence for their recorded source snapshots. | Pending user execution. |

The [progress review](test-results/2026-12-13-progress-review.md) archives the
corrected aircraft/backend run, partial legacy full pipeline and current CUDA
run-start metadata. No checkpoint/event file is loaded to infer policy quality
or exact training iteration. Current source/lockfile comparison is a static
file check only. No tests, training, inference or numerical comparisons were run.

## Commit preparation static checks (CHG-068)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-370 | SCP-008/010/011/014/022/023, VAL-009 | Review commit scope, licensing/provenance, excluded local artifacts and the post-format source snapshot. Distinguish scoped static formatting/lint/syntax/asset-byte checks from unrestricted lint and runtime tests. | Formatting, Ruff `E4,E7,E9,F`, Python 3.10 syntax and asset-byte checks Passed. Unrestricted Ruff Failed with remaining platform/style findings. Manual review is Planned; current runtime regression is Pending user execution. |

[Commands, tooling and evidence limits](test-results/2026-12-13-precommit-static.md).
No project module was imported or executed. No tests, training, inference,
simulation or benchmarks were run, and no dependency was installed or changed.

## Workspace development tooling (CHG-068)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-370 | SCP-009/016, ARC-012 | Check the root dev declaration and lockfile, preserve existing member resolutions, and launch `ruff --version` through a temporary uv environment with only the dev group installed. | Passed. `uv lock --check --offline` succeeded and the isolated tool command reported Ruff 0.16.1. |

## Aircraft visual resource loading (CHG-085)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-398 | SCP-007/008/012/014/022/023, ARC-011, NUM-002/003, VIS-013/014 | Five methods cover catalog/relative resource resolution, path boundary, GLB passthrough, conversion of the actual FlightGear AC with embedded textures, and one-time mesh load with selected CG and pose updates. Existing real Viser playback verifies a GLB scene handle. | Passed at `23ddd20`, user 3D acceptance and `cpu.0V7E1W` (CHG-089). |

See [the resource and regression contract](27-flight-viewer.md#aircraft-resource-descriptors-and-static-visual-meshes-chg-085).

## Aircraft-independent playback resources (CHG-086)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-399 | SCP-022/023, VIS-015 | Two additional `test_visual_assets.py` methods exercise an SGS glider fixture catalog, its actual JSBSim XML, a temporary OBJ mesh converted into the Viser scene, and the same catalog selection inherited by the C172P piston profile. Review the registration/play workflow, the C172P mesh and texture subset, its license and credits, and the removal of the unused Blender source. | Passed at `23ddd20`, `cpu.0V7E1W` and CHG-086 asset review (CHG-089). |

See [the shared resource configuration contract](27-flight-viewer.md#aircraft-independent-descriptor-selection-chg-086).

## README viewer example (CHG-087)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-400 | VIS-001/004 | Manually compare the README Bash block with the requested C172P zero-action command, including CPU, two environments and 2990 steps. | Passed (documentation review). |
| TST-401 | VIS-001, CHG-088 | Compare both Viser commands with the trained-agent options in `play.py` and the Milestone 2 checkpoint, export and metadata paths. | Passed (documentation review). |

## Level trim (CHG-090)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-402 | TRM-001, FDM-007, SCP-014/022 | Synthetic longitudinal and full solutions, independent command names, infeasible row isolation, immutable live state, invalid settings and still-air constraint. | Passed on CPU in `cpu.1hWzyp` (CHG-092). |
| TST-403 | TRM-002/003, FDM-007, BKE-008/026, ENV-016, SCP-022/023 | C172P multi-condition body and shaft residuals, prepared fuel flow, 30-tick drift, compatible snapshot restore and rejection of mismatched controls, task defaults, zero actions, partial reset and trim report review. | Automated checks Passed in `cpu.1hWzyp` (CHG-092). Playback report review Pending user execution. |

[User-run commands, budgets and outputs](29-level-trim.md#user-run-checks).

## Flight episode documentation (CHG-091)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-404 | ENV-001/005–008/016/017, TRM-003 | Compare the README example with C172P registration, aircraft configuration, command, reward, evaluation and termination terms. Check the strict altitude boundary, reset events, final observations and training counter initialization against the environment and runner. | Passed (manual source review only). |

## Parallel flight display and reset variation (CHG-093)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-405 | VIS-003/014/016, SCP-023 | In `test_flight_viewer.py` and `test_visual_assets.py`, check bounded row order, fallback glyphs, model attributes, batched GLB transforms and CG offsets, single selection, trail continuity and unchanged native states. Include the real Viser service without a browser. | Pending user execution |
| TST-406 | ENV-018, TRM-003, SCP-022/023 | In `test_flight_reset.py`, check NED bounds, invalid parameters, varied poses and speeds, trim control preservation, fixed targets, seeded train/play parity, reordered partial and automatic resets and explicit state override. | Pending user execution |
| TST-407 | VIS-016, ENV-018 | Follow the [manual browser check](27-flight-viewer.md#parallel-aircraft-display-chg-093) with four parallel starts. Confirm independent attitudes, visible labels, selected-only display, actual positions, camera framing and fresh reset samples. | Pending user execution |
| TST-408 | VIS-017, CHG-094 | Check fixed GLB and glyph slots, hidden ID replacement, label emphasis, selected episode, camera continuity and subsequent follow in `test_flight_viewer.py` and `test_visual_assets.py`. Repeat the [paused browser check](27-flight-viewer.md#stable-environment-selection-chg-094). | Pending user execution |
| TST-409 | VIS-018, CHG-095 | Check that only Playback is mounted, no separate panels or plots are created, status and scene controls work and the selected flight snapshot survives. Run the retained component fixture separately in `test_flight_panel.py`. Check the [browser layout](27-flight-viewer.md#playback-only-viewer-chg-095). | Pending user execution |
| TST-410 | VIS-019, SCP-022/023, CHG-096 | In `test_live_analysis.py` check a different task schema, selected-row readback, optional labels, finite values, reward semantics, deduplication, late channels, overflow, automatic reset and independent readers. | Pending user execution |
| TST-411 | VIS-019/020, CHG-096 | Check the workspace assets and read-only Viser feed in `test_live_analysis.py`. Exercise initial state, named C172P task signals, single steps, manual reset, environment selection and final snapshot in `test_flight_viewer.py`. Run the [CPU script](27-flight-viewer.md#online-signal-analysis-chg-096). | Pending user execution |
| TST-412 | VIS-019/020, CHG-096 | Run the [browser preview](27-flight-viewer.md#online-signal-analysis-chg-096) and check synchronized 3D and chart views, live follow, search, overlay units, cursor and reset boundaries, and shutdown. | Pending user execution |
| TST-413 | VIS-021, CHG-097 | In `test_live_analysis.py`, check embedded assets, English controls, escaping, coalesced updates, late readers, row switches and cleanup. Follow the [browser checklist](27-flight-viewer.md#main-page-integration-chg-097) for one port, live views, drag and keyboard resizing, ratio retention and equal-width reset. | Pending user execution |
| TST-414 | VIS-022, CHG-098 | Follow the [fixed header review](27-flight-viewer.md#fixed-workspace-header-chg-098) for stable navigation, divider bounds, chart resize and native 3D input. | Pending user execution |
| TST-415 | VIS-023, SCP-022, CHG-099 | Check generic references, late channels, unit mismatches, missing feedback, reset and C172P column bindings in `test_live_analysis.py` and `test_flight_viewer.py`. Review [comparison charts and search](27-flight-viewer.md#task-comparisons-chg-099). | Pending user execution |
| TST-416 | VIS-024, CHG-100 | Check explicit target labels, units and paired feedback in `test_flight_viewer.py`. Review [readability and reference frames](27-flight-viewer.md#target-reference-frames-chg-100) in the browser. | Pending user execution |
| TST-417 | VIS-025, CHG-101 | Review [RL group labels](27-flight-viewer.md#rl-signal-group-labels-chg-101), search, tooltips and comparison charts in the browser. | Pending user execution |
| TST-418 | VIS-026, CHG-102 | Review [RL signal sources](27-flight-viewer.md#rl-signal-sources-chg-102) after stepping, including the RL-only filter, tooltips and unchanged simulator labels. | Pending user execution |
| TST-419 | ENV-019, CHG-103 | Check training horizon, unlimited play, altitude reset, explicit play horizon, finite reward logs and independent step budgets in the [CPU suite](27-flight-viewer.md#continuous-play-and-live-history-chg-103). | Pending user execution |
| TST-420 | VIS-027, CHG-103 | Check sliding history, marker eviction, automatic and manual resets, pause, row selection and browser continuity beyond 300 samples in the [live review](27-flight-viewer.md#continuous-play-and-live-history-chg-103). | Pending user execution |
| TST-421 | VIS-028, CHG-104 | Check resumed rate windows, phase times and JSON in the viewer suite. Compare one and four visible aircraft at constant batch size using the [timing procedure](27-flight-viewer.md#viewer-timing-chg-104). | Pending user execution |
| TST-422 | SCP-024, CHG-105 | [Manual review](28-task-organization.md#task-guides-chg-105) of the index, template and four task guides against registered IDs, settings, termination rules, commands and outputs. Documentation only. | Passed |
| TST-423 | ENV-020, SCP-024, CHG-106 | Compare train and play tables with all four registrations. Use [test_flight_reset.py](28-task-organization.md#task-termination-by-mode-chg-106) for independent thresholds and horizons, local resets, omitted and empty task terms, and explicit time limits. | Pending user execution |
| TST-424 | ENV-021/022, CHG-107 | Synthetic recovery direction, navigation-frame climb offset, angular wrapping, drift, settling, overshoot, partial reset isolation and action RMS in [test_cruise.py](../tests/integration/test_cruise.py). | Pending user execution |
| TST-425 | ENV-021/022, CHG-107 | Check registration, legacy policy shape, disturbed trim, throttle clipping, true airspeed, rate reset, terminal samples and aggregate reports in the [CPU checks](30-cruise-control.md#user-verification). | Pending user execution |
| TST-426 | ENV-023, CHG-107 | Run one CPU PPO update, automatic export evaluation and matched checkpoint inference in [test_cruise_training.py](../tests/integration/test_cruise_training.py). | Pending user execution |
| TST-427 | ENV-021–023, SCP-024, CHG-107 | Review the [task guide](../docs/tasks/Jsblab-Cruise-C172P.md) against registration and compare continuous tracking, held-out seeds and control signals. The [user evaluation](30-cruise-control.md#exported-policy-evaluation-2026-12-22) has 4.57% joint tolerance coverage and no 120 s sustained holds at seed 100. Baseline, checkpoint and held-out comparisons remain pending. | Failed |
| TST-428 | PRF-001, CHG-108 | [Backend profiler](../packages/jsbsim_torch/tests/test_physics_profile.py) checks deterministic exclusive intervals, exception cleanup, warmup, stopping, user components, batch counts and replay. Both backend suites passed in [unified acceptance](31-physics-profiling.md#unified-acceptance-results-2026-12-22). | Passed |
| TST-429 | VIS-029, PRF-001, CHG-108 | [Play and Viser](../tests/integration/test_flight_viewer.py) automated checks passed in unified acceptance; manual review of the live [panel](../docs/flight-viewer.md#physics-breakdown) remains pending. | Pending user execution |
| TST-430 | PRF-001/002, CHG-108 | Locate dominant operations in a complete CPU capture and repeat after XML and table changes with matching workload. [User reports](31-physics-profiling.md#cpu-experiment) show 396.32 → 327.32 ms, matching reward and zero faults. | Passed |
| TST-431 | PRF-002, NUM-002/003/004/010, CHG-108 | [CPU regression](31-physics-profiling.md#unified-acceptance-results-2026-12-22) passed grouped and independent table values and gradients, dependent expressions, mixed grids and stage-local rotation reuse with moving CG. | Passed |
| TST-432 | PRF-002, CHG-108/109 | The [rotation capture](31-physics-profiling.md#cpu-experiment) records 251.26 ms after 327.32 ms with identical aggregate task metrics and zero faults. | Passed |
| TST-433 | PRF-003/004, CHG-109 | [Regression procedure](31-physics-profiling.md#user-verification) covers offset tanks, mixed Mach curves, low-speed flow, control lifetime, stage sharing, rotation formulas and Viser dispatch counts. Check the full backend suite count in both wrappers. | Pending user execution |
| TST-434 | PRF-003, CHG-109 | The [batch capture](31-physics-profiling.md#cpu-experiment) records 210.63 ms. One flight control evaluation, 192 table calls, 84 mass samples, unchanged task metrics and zero faults. | Passed |
| TST-435 | PRF-004, CHG-109 | The [stage capture](31-physics-profiling.md#cpu-experiment) records 198.61 ms. Both stage rotation and rigid-body dynamics run 48 times with unchanged task metrics and zero faults. | Passed |
| TST-436 | PRF-005, CHG-110 | The [opt-in compiler checks](31-physics-profiling.md#unified-acceptance-results-2026-12-22) passed warmup isolation, failed compilation, row faults, partial reset, numerical agreement, exact replay and synthetic dynamics. | Passed |
| TST-437 | PRF-005, CHG-110 | User-run [CPU trace and fusion inspection](31-physics-profiling.md#compiled-cpu-results) recorded 147.51 ms mean, 149.03 ms p95 and zero faults. | Passed |
| TST-438 | VIS-030, PRF-005, CHG-110 | Compare Viser host physics with profiling off against 170 ms at the same batch, agent and seed. Observe Actual RT separately. [Commands](31-physics-profiling.md#compiler-verification). | Pending user execution |
| TST-439 | PRF-006, CHG-111 | Mixed XML dimensions, dependency ordering, multirotor wind queries, compiled/eager aircraft states and CPU regression passed in [unified acceptance](31-physics-profiling.md#unified-acceptance-results-2026-12-22). | Passed |
| TST-440 | PRF-006, CHG-111 | Complete four-environment CPU capture with 101.53 ms mean and 109.32 ms p95, within the 120 ms target. [Evidence](31-physics-profiling.md#unified-acceptance-results-2026-12-22). | Passed |
| TST-441 | PRF-007, VIS-031, CHG-111 | CUDA regional and graph mode parity, faults, changed mass, partial reset, snapshot replay and graph profile accounting passed in [compiler checks](31-physics-profiling.md#unified-acceptance-results-2026-12-22). | Passed |
| TST-442 | PRF-007, CHG-111 | All three 2,048-row CUDA profiles and two-update Cruise PPO runs completed. [Aggregate throughput](31-physics-profiling.md#unified-acceptance-results-2026-12-22) reached 39,073 env steps/s in graph mode. | Passed |
| TST-443 | PRF-008, CHG-112 | All four CPU and CUDA compiler checks Passed, including CUDA graph to compiled and compiled to eager fallback, strict overrides, state/profiler isolation, invalid inputs and broken callbacks. [Evidence](31-physics-profiling.md#automatic-mode-acceptance-2026-12-22). | Passed |
| TST-444 | PRF-008, VIS-032, CHG-112 | [Unified acceptance](31-physics-profiling.md#automatic-mode-acceptance-2026-12-22) selected compiled by default on CPU (99.95 ms mean) and cuda-graph on CUDA (18.63 ms mean for 2,048 rows). Both training and play checks Passed. | Passed |
| TST-445 | SCP-024, CHG-113 | Static documentation review confirmed all five task-guide paths exist, the relocated training, play and resume sections are present, and the root README has no inline train/play commands. | Passed |

## Milestone 3 flight control (CHG-114)

| Test ID | Requirement | Acceptance and evidence | Status |
| --- | --- | --- | --- |
| TST-446 | CTL-001 | CPU feedback-controller direction, reordered action channels, bounds, baseline play for Heading/Cruise/Control and matched comparison. `test_flight_control.py`. | Passed (CHG-114) |
| TST-447 | CTL-002 | Shared evaluation channels, committed terminal observations, partial reset, joint coverage, wrap and legacy tracking fields. `test_flight_control.py`, `test_cruise.py`, `test_track_task.py`, `test_flight_reset.py`. | Passed (CHG-114) |
| TST-448 | CTL-003 | Control command ranges and errors, batch reset isolation, train/play limits, action/reward layout and safety envelope. `test_flight_control.py`. | Passed (CHG-114) |
| TST-449 | CTL-001–003 | CPU short PPO/export/checkpoint tests and CUDA batched smoke training, matched classical rollout and report. `verify_milestone3.sh`. | Passed (CHG-114) |
| TST-450 | CTL-003 | Full Control and revised Cruise-Joint training and held-out evaluations with declared joint and sustained-hold thresholds and zero faults/envelope terminations. The legacy Cruise failure remains recorded in contract 30. | Passed (CHG-116) |
| TST-451 | CTL-004 | Load a validated frozen controller within higher-level position/path tracking; check independent command frequencies, reset isolation and compatibility on CPU/CUDA. | Planned |
| TST-452 | CTL-005 | Reproducible disturbance/randomization and matched policy robustness comparisons. | Planned |
| TST-453 | CTL-006/007 | Navigation obstacle avoidance under explicit flight and sensing constraints; later multi-aircraft formation and shared-world interaction tests. | Planned |
| TST-454 | CTL-003 | Physical-unit normalization priors, unchanged reset samples, bounded actions, new reward/envelope configuration and legacy regressions. CPU `verify_milestone3.sh cpu`. | Passed (CHG-116, 25 CPU methods) |
| TST-455 | CTL-003 | Conditioned fresh Control and Cruise-Joint PPO, CPU export/checkpoint equality and CUDA two-update smoke comparisons. Check seed, normalization record, actual physics mode and faults. `verify_milestone3.sh cpu/cuda`. | Passed (CHG-116) |
| TST-456 | CTL-003 | Full P1 quality runs with 300 updates and three matched held-out evaluation seeds per task, 80% joint coverage and sustained hold, zero faults/task terminations. `verify_milestone3.sh p1-control` and `p1-cruise`. | Passed (CHG-116, six quality comparisons) |

Commands, resource estimates and output locations are in [contract 32](32-hierarchical-flight-control.md#user-verification).
The [CHG-116 evidence record](test-results/2026-12-23-milestone3-p1-acceptance.md)
preserves the actual user-run results and the accepted scope.
