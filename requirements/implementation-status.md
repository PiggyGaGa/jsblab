# Requirement implementation status

This ledger separates implementation progress from README documentation. Code written, tests prepared, and tests passed are different states. User-provided results are evidence only for the corresponding implementation revision; they do not automatically cover later edits.

## Current boundary

Review date: **2026-12-19**, through CHG-086. Branch `develop`; Milestone 1
baseline `1411ce0`. Aircraft/framework/cleanup work was committed as `f760e65`;
CHG-068 records its static preparation. CHG-078 assembles the subsequent
viewer/spatial/packaging/evidence work for the user-requested English commit
and publication to origin/develop, separately from that baseline. The current
summary below supersedes earlier dated boundary descriptions. Evidence and
revision limits are detailed in the [progress review](test-results/2026-12-13-progress-review.md).

| Area | Implementation | Validation boundary |
| --- | --- | --- |
| Generic foundation / Milestone 1 | Committed foundation and standalone batched backend. | Passed at the recorded milestone revision; historical CPU/CUDA/native/installation evidence is retained. |
| Aircraft dynamics / loading | XML catalog, piston/propeller/fuel composition and aircraft batch runtime present. CHG-083 removes fixed checksum manifests and catalog baseline-byte/dependency-set rejection; valid current XML edits use the shared reader. | Historical aircraft integration 31/31 and backend 245/245 Passed; corrected TST-354 Passed. Editable-loading regression TST-395 is Pending user execution and TST-396 manual review is Planned. Source digests/model identity and old checkpoint guards remain; no new runtime run is claimed. |
| Short native aircraft comparison | Offline C172P reference/export/comparison tools present. | Historical six-criterion short open-loop trace Passed. Full policy quality and broader native equivalence are not established. |
| Copied framework and source cleanup | Native flight binding, shared managers, task registry, typed train/play/resume/export, and post-terrain cleanup implemented. | Historical 26 CPU functional methods Passed, source guard Failed; current post-cleanup regression is Pending user execution. TST-368 manual review is Planned. |
| Objective-based task layout | CHG-082 moves the existing C172P variants into basic_control with shared environment/MDP and config/c172p profiles. Tracking, takeoff_landing, navigation and multi_agent packages are unregistered scaffolds. Registry/importer, IDs and numerical definitions are retained. | ENV-015–017: TST-393 manual review Planned; TST-394 and all post-relocation runtime checks Pending user execution. Historical training/task results remain evidence for their recorded source revisions, not automatic acceptance of relocated code. |
| Optional sensing / rendering | User-selected MuJoCo sensor/viewer references retained behind lazy exports. | Sensor and MuJoCo rendering bindings remain Planned as native flight capabilities; TST-369 import/export-boundary checks are Planned. The new standalone native Viser display has its own Pending boundary below. |
| Native flight browser playback | CHG-072 implements optional Viser aircraft/trajectory display and playback controls, reusing BaseViewer and extracted upstream widgets. CHG-075 corrects fixed-quaternion expansion for batched poses. | User-run cpu.lSE1Pg: 15 backend state tests Passed; viewer 11/12 successful with one batch-transform error, overall Failed. Playback and CLI/native-service subsets Passed. Corrected batch transform, unreached panel/headless checks and final source guard are Pending user execution. [Evidence and retry](test-results/2026-12-13-flight-viewer-first-run.md). |
| Common flight panels | CHG-073 adds task-independent flight/control/environment/mass/capability panels and reused mjlab history plots. Aircraft-owned bindings provide piston rotor/fuel readings; task panels are deferred. Package notices are updated with retained upstream attribution. | CHG-074: user reports play/browser display works after the panel changes; startup/display portion of TST-379 Passed (user-reported). Remaining manual checks, TST-376–378 automated checks and TST-380 notice review remain Pending user execution/review. [Evidence scope](test-results/2026-12-13-flight-panel-browser.md). |
| Separate attitude/position and native readouts | CHG-076 adds fixed-origin attitude mode, independent trajectory camera state, dockable position plots, reused plot selection and native read-only numbers/vectors/sliders/capacity bars. Task panels/custom instruments remain deferred. | VIS-008–010, TST-381–384 Pending user execution. No new runtime validation is claimed. Existing failed viewer-script evidence and batch-fix rerun boundary remain unchanged. [Contract](27-flight-viewer.md#separate-attitude-position-and-native-readouts-chg-076). |
| Spatial trajectory panels | CHG-077 adds optional Plotly through native Viser add_plotly: independent 2D/3D actual ENU paths sharing the bounded scene trail, limited redraw rate and per-chart navigation; attribute histories return to an auxiliary tab. | VIS-011/012, TST-385–388 Pending user execution. Dependency lock metadata is updated; no project/plot/server/test execution by the assistant. [Contract and user commands](27-flight-viewer.md#independent-spatial-trajectory-panels-chg-077). |
| Aircraft visual mesh | CHG-085 adds resource descriptors, copies FlightGear C172P geometry and textures, and binds in-memory static source-format conversion to the existing aircraft scene. CHG-086 shares registered resource selection across aircraft profiles and removes the copied Blender developer file. | VIS-013–015 and TST-398/399 Pending user execution, including C172P browser alignment, SGS fixture conversion and native service regression. Future ProjectAirSim visualization integration is Planned. [Contract](27-flight-viewer.md#aircraft-resource-descriptors-and-static-visual-meshes-chg-085). |

CHG-077 also recovers historical cpu.EqRnkf overall Passed evidence for the
original viewer/panel/batch-fix rerun (15 backend, 12 viewer, 8 panel methods,
headless and source guard). It contains no later flight-display/spatial stages;
those remain Pending user execution. This supersedes the older rerun-Pending
boundary only. [Recorded source scope](test-results/2026-12-14-spatial-trajectory-static.md).
| Current Milestone 2 CUDA experiment | Run `2026-12-13_17-45-04_milestone2`: CUDA, 256 environments, 24 rollout steps, 300 updates, seed 42. | Completed through iteration 299. User-run checkpoint/export inference and both baseline-improvement gates Passed at seed 100, 16 environments, 299 steps, with zero recorded faults. Both policy reports agree on all summary values. Two short continuation runs reached iteration 300 with finite logged metrics and fresh exports. [User evidence](test-results/2026-12-13-policy-acceptance.md), CHG-071. |
| Complete Milestone 2 acceptance | Training/inference/resume recipes and comparison gate available. | Requested training/inference/baseline/short-continuation workflow completed; corresponding TST-358/363 CUDA portions Passed. Precise tracking/generalization, fresh per-action export equality, parameter/counter assertions and a clean whole-suite/source guard are not established by this run. Existing historical numerical and smoke evidence retains its original limits. |

This review updates documentation and archives existing reports only. It does
not execute tests, training, inference or numerical verification. A training
checkpoint filename or a training budget is not a policy-quality pass.

## Roadmap capability snapshot (CHG-080)

CHG-084 prepares the accumulated roadmap/task/asset changes for the requested
English commit and normal origin/develop push. Static checks cover 22 changed/new
Python files and both changed shell runners; runtime/manual acceptance remains
Pending user execution/Planned. Git establishes the actual publication result.

Date: 2026-12-14. Traceability: SCP-006/008/011/012/022/023,
APP-001–009, VAL-001–009, TST-391. This section maps existing implementation
and evidence to the roadmap; it records no newly executed checks or capabilities.
The user explicitly requested method and status columns in the README roadmap.
That dated summary is an exception to the default of keeping progress out of the
README; this ledger remains the detailed status source.

CHG-082 maps these workstreams to the new objective-based task families;
workstreams are not directories. Existing tasks now live under basic_control;
the other four family packages are scaffolds. The README includes this updated
layout and retains the separate workstream table. Runtime acceptance after the
relocation remains Pending user execution under TST-394.

| Stage | jsblab implementation | Recorded verification and remaining boundary | mjlab reuse boundary |
| --- | --- | --- | --- |
| 1: basic control/fair comparison | C172P altitude/ground-track and random-turn tasks, PPO training/play/export/resume available. Backend PID components are not a tuned aircraft-control baseline. | CHG-071 user-run heading-task workflow and zero-action comparison Passed within the archived scope. Turn-policy quality, other basic tasks and tuned classical-control comparisons are not established. | Copied registry, managers, runner and VecEnv lifecycle are in use. Aircraft control laws require separate integration. |
| 2: dynamics/efficiency | Generic batched backend, selected native module comparisons and short C172P open-loop reference tools available. | Historical declared CPU/CUDA/native and short aircraft comparisons Passed at their recorded revisions. Broad model equivalence and unified physics/environment/training performance acceptance are not established. | Batched execution and logging structure are reusable. MuJoCo/Warp plant behavior is not the JSBSim reference. |
| 3: robustness/adaptation | Backend wind, fuel/variable mass and actuator components plus copied event/curriculum and observation tools exist. | Component results retain their historical scope. Dedicated robust/fault-tolerant policy tasks, physical degradation scenarios and held-out controller comparisons remain Planned. | Scheduling, noise/history/delay and curricula are ported mechanisms; flight physical terms and evaluation are separate work. |
| 4: configurations/complex flight | Direct-drive piston/fixed-pitch aircraft assembly, generic force/propeller and point-contact components exist. | Complete multirotor, VTOL, helicopter, takeoff/landing and recovery task acceptance remain Planned; generic components and XML assets do not imply ready aircraft. | Configuration, registry and managers are reusable. Robot plant assets do not supply missing aircraft physics. |
| 5: decisions/perception/multiple aircraft | Shared command/observation lifecycle exists; optional MuJoCo sensor references are retained. | Native flight sensing, interaction geometry and hierarchical/perception/multi-aircraft task acceptance remain Planned. Browser rendering and independent batched environments are not these capabilities. | Camera/raycast implementations remain MuJoCo/Warp-bound port references; no native sensor or multi-agent acceptance is inferred. |

TST-391 manual review is Planned. No runtime status above is upgraded by this
documentation update; historical failures and later Pending boundaries remain.

### Task-layout static boundary (CHG-082)

[Source-only checks](test-results/2026-12-14-task-layout-static.md) Passed:
13 relocated definition ASTs and the registration loop match HEAD; four future
packages contain no executable statements. Python 3.10 syntax and scoped Ruff
format/lint cover 20 files; shell syntax/whitespace also Passed. No project
imports, tasks, tests, inference or training were run. TST-393 manual review
remains Planned and TST-394 runtime regression remains Pending user execution.

### Detailed change boundaries

- **Pre-commit static preparation**, CHG-068. Formatting, scoped Ruff correctness checks, Python 3.10 syntax parsing and asset-byte checks Passed. The unrestricted Ruff rule set retains platform/style findings (Failed); runtime regression is Pending user execution. [Exact scope and limits](test-results/2026-12-13-precommit-static.md). Earlier source manifests are historical snapshots, not this later revision's byte identity.
- **README quick and Milestone 2 workflows expanded**, CHG-065. Document separate CPU workflow-validation and single-CUDA training budgets, checkpoint/export inference, additional-update continuation, timestamped outputs and recovery scope. TST-367 manual review is Planned. This documentation-only update changes no runtime code or executable tests and establishes no new execution/convergence evidence. See the [README recipes](../README.md#get-started).
- **Copied jsblab terrain subsystem removed**, CHG-064. Delete the eight-file `jsblab/terrains/` directory and terrain visualizer, plus the old terrain randomization/flat-patch reset callbacks and renderer documentation reference. Keep independent raycast/height-sensing references. The entire native `jsbsim_torch` package, including ground/contact code, tests and tools, is unchanged. This supersedes CHG-062/063's terrain retention decision. TST-366 manual review is Planned; existing 25-method flight core and 24-method native contact checks are Pending user execution. [Scope, commands, resources and outputs](26-upstream-content-cleanup.md#user-run-terrain-removal-verification-chg-064). No assistant tests or project execution.
- **Robot-specific contents reviewed within retained directories**, CHG-063. Delete 23 additional files: remaining locomotion/imitation tasks and evaluator, arm IK, tendon randomization and tactile sensor. Remove muscle implementation/exports and six stair/footstep terrain classes/presets plus matching references. Retain control/motor, generic terrain and sensing components for concrete future flight uses. [Second-pass decisions and test audit](26-upstream-content-cleanup.md). Current test directories contain flight/backend checks, not a robot-only suite; these tests remain. TST-365 manual review is Planned; the existing flight CPU smoke regression is Pending user execution. No tests or training were run by the assistant.
- **Unrelated copied robot examples removed**, CHG-062. Remove 32 task/configuration/model/demo files and robot presets in two retained tools. Keep shared components with potential flight uses, native aircraft assets, licenses and evidence. [Scope and retention rationale](26-upstream-content-cleanup.md). TST-364 manual review is Planned; discovery and the existing 26-method CPU smoke regression are Pending user execution for this revision. No previous pass or failed source guard is relabeled.
- **26 CPU port-smoke functional methods Passed; source guard Failed**, CHG-061. User run `smoke.ryBGSH` passed the 18/3/4/1 groups, including real PPO, periodic checkpoints, exact export equality and continuation from iteration 1 to 2. Nine inactive robot Python files were removed during execution; all retained source bytes were unchanged. The overall shell status remains Failed, with a clean guard rerun Pending user execution. [Archived evidence](test-results/2026-12-13-mjlab-port-smoke.md). CUDA, full tracking/native acceptance and TST-233 manual review are separate.
- **User-copied mjlab source adapted for flight entry points**, CHG-060. Typed configuration, task registry, managers, standard logging/checkpoints, resume selection and train/play now use the copied functionality. Backend-specific simulation/entity/scene, reset/fault and RNG bindings are documented in [contract 25](25-copied-mjlab-flight-adaptation.md). The 25-method port core and 26-method smoke suite are Pending user execution. The new fixture supersedes current applicability of earlier environment passes; historical evidence is retained. Multi-GPU, ONNX, native comparisons, performance and unadapted robot/rendering modules have no new acceptance evidence.
- **mjlab functionality reuse gaps identified**, CHG-059. [The static audit](24-mjlab-reuse-audit.md) records eight findings across configuration, task dispatch, logging/checkpoints, resume, playback, managers, rewards and observation utilities. CHG-060 supplies the implementation against the new source copy; TST-233 still needs manual review. The CHG-058 name-only alignment is superseded. No historical pass evidence is relabeled.
- **mjlab-style training CLI prepared**, CHG-058, SCP-023. Training now generates experiment/timestamp directories and uses mjlab names for common training arguments. The unified workflow and usage examples are updated. TST-359's three CLI/path checks and the changed TST-358 training workflow are Pending user execution; previous physics evidence is unchanged.
- **Milestone 2 first unified run**, CHG-056. Preserve the initial 30 successful aircraft methods and one TST-354 test-code error. CHG-066 records the existing corrected rerun: 31/31 aircraft and 245/245 backend methods Passed, plus a historical six-criterion short native trace. The copied-framework cleanup revision and full policy acceptance remain separate. [Initial failure](test.md#milestone-2-first-unified-run-and-test-correction-chg-056); [recovered later evidence](test-results/2026-12-13-progress-review.md).
- **Milestone 2 implementation prepared for unified acceptance**, CHG-053–055. The shared airborne XML model couples piston power, shaft loads, routed fuel, and aerodynamic controls. The C172P heading and random-turn tasks use the manager environment. The PPO training, checkpoint continuation, standalone TorchScript evaluation, and pinned native trace workflows are implemented. [Unified commands and resources](23-generic-milestone.md#unified-milestone-2-acceptance).
- **Milestone 2 fixed-pitch XML propeller loads implemented**, CHG-052. TST-351 Passed on CPU in the first unified run. [Propeller contract](23-generic-milestone.md#fixed-pitch-propeller-loads).
- **Shared aircraft catalog implemented**, CHG-050. C172P and C172R XML entry points and their dependencies are registered as data. TST-350 Passed on CPU in the first unified run. [Aircraft XML loading contract](23-generic-milestone.md#xml-source-loading).
- **Milestone 2 XML asset snapshot copied to both packages**, CHG-049. TST-349 Passed inventory and tagged-blob verification for both copies of the 345 JSBSim v1.3.3 XML files and 15 attribution or reference files. Model import and flight dynamics continue to use their per-model acceptance criteria. [Asset inventory](23-generic-milestone.md#bundled-jsbsim-xml-snapshot).
- **Milestone 1 Passed**, CHG-045. The user completed the CPU (`cpu.QpJz4b`), CUDA (`cuda.MOmZll`), and corrected independent installation (`isolated.oEazGX`) runs. All 23 environment/PPO tests, 245 backend tests on each device, 12 metrics in each native cell, both throughput baselines, and the independent runtime probe Passed. TST-228 and TST-229 Passed static review. [Milestone 1 evidence](test-results/2026-12-12-milestone1.md).
- TST-109's corrected run Passed in 1.471 s and the two initial package-path failures remain in the record (CHG-044/045). The isolated source manifest differs from the CPU/CUDA manifests only in the corrected test. [Isolation log](test-results/2026-12-12-milestone1/isolated-oEazGX/isolated-backend.log).
- **Milestone 2 XML and SI airframe data implemented**, CHG-047/048. The C172P catalog checks the three fixed v1.3.3 source digests. Geometry, dry mass, and fixed liquid-tank declarations load into SI and build existing batched mass/fuel components. TST-347/348 Passed on CPU in the first unified run. [Milestone 2 scope](23-generic-milestone.md#milestone-2--c172-training-and-inference).
- **Initial jsblab environment port CPU verification Passed**, CHG-040. All seven tests completed in 0.078 s of unittest time. This includes five native batched environment tests (TST-339) and two rsl-rl VecEnv and rollout storage tests (TST-340). [CPU test log](test-results/2026-12-12-jsblab-env-cpu.log).
- The first jsblab CPU invocation **Failed during test discovery** from `thirdparty/`, CHG-039. The root-anchored command subsequently completed all seven tests. [Original traceback](test-results/2026-12-12-jsblab-env-discovery-failed.log).
- **Full fuel-increment regression Passed on CPU and CUDA: 245/245 each**, CHG-036/037. The targeted 31-method CPU run also Passed. CPU/CUDA unittest durations are 14.711 s /38.018 s with zero failures, errors, or skips and matching source-set records. Those runs cover the CHG-035 backend snapshot. CHG-044 later passed the updated constant-mass native regression. [CPU evidence](test-results/2026-12-12-fuel-cpu-verification.md). [RTX-3060 CUDA evidence](test-results/2026-12-12-fuel-cuda-verification.md).
- CHG-035 adds bounded reservoirs, stage gross mass/CG/inertia and co-moving-removal runtime/assembly. [Contract/equations/commands](21-fuel-and-variable-mass.md). Full discovery is 245 and generic selection 129. Earlier CPU/CUDA/native passes below retain their historical source scope; CHG-036 supplies current shared-code CPU regression.
- **Native comparison matrix Passed: 4/4 CPU/CUDA x float32/float64 cells, 12/12 metrics each**, CHG-032–034 / TST-313/334. Zero failed/nonfinite elements, original tolerances, matching native-reference/backend digests. [Complete matrix, reports and errors](test-results/2026-12-12-native-comparison-matrix.md). The planned CUDA/native stage is complete for its declared scope.
- CHG-031 confirms **all 214 CUDA methods Passed** on cuda:0 / NVIDIA GeForce RTX 3060, unittest duration 32.540 s, zero failures/errors/skips. The Python source-set digest matches the complete CPU run. [CUDA and native-generation evidence](test-results/2026-12-12-cuda-and-native-generation.md).
- **Native generation TST-312 Passed after the CHG-030 correction**, CHG-031: fixed JSBSim v1.3.3 source, successful helper compile/link/export, final attributed reference JSON generated. Preserve the [earlier failure](test-results/2026-12-12-native-export-build-failed.md). Backend physics/dependencies are unchanged; CHG-032 verifies the CPU float64 numerical cell separately.
- CHG-029 supplies the CPU/CUDA x float32/float64 comparisons (TST-313/334), all Passed in CHG-032–034. Native scope is limited to the exported rotation/table/function/dry-atmosphere/fixed-frame derivative cases. [Workflow, resources and artifact paths](20-cuda-native-verification.md).
- **Full CPU regression Passed: all 214 methods**, CHG-028. Zero failures/errors/skips; unittest duration 12.573 s, runner wall time 15.818 s. [Archived report and log](test-results/2026-12-12-generic-backend-214-tests.md). This covers the previous 190 methods and all 24 contact methods together, including shared exports/assembly and the corrected TST-325 fixture.
- CHG-026 adds BKE-027–029 translating-plane geometry, compliant point/skid contact and strict runtime assembly. The earlier targeted 24-method CPU pass is recorded under CHG-027. [Archived report and log](test-results/2026-12-12-contact-24-tests.md). CHG-028 confirms full regression on the identical recorded source digest.
- The user executed the full CPU runner: **190 methods, 189 passed, one fixture error; overall Failed** (CHG-024). [Complete evidence](test-results/2026-12-12-generic-backend-190-tests-failed.md).
- The user then executed the targeted TST-325 rerun: **all eight methods Passed on CPU**, including the corrected overflow fixture (CHG-025). unittest duration 1.667 s; runner wall time 5.134 s. [Report and log](test-results/2026-12-12-sampled-simulation-8-tests.md). No backend code or tolerance was changed and the assistant did not rerun verification.
- Current recorded environment (CHG-028): CPU, Python 3.10.12, Torch 2.14.1+cu130, eight Torch threads; unittest duration 12.573 s. CUDA build metadata does not establish CUDA execution.
- CHG-023 supplies 74 methods for TST-320–328 and reporting runner TST-329. All groups now have individual CPU pass evidence across CHG-024/025 snapshots; this does not make the earlier failed full run a pass.
- CHG-020 records 94 user-executed tests passing in 5.305 s. Device, dependency versions and tested-source digest were not supplied. [Archived evidence](test-results/2026-12-12-generic-backend-94-tests.md).
- CHG-021's 22 methods and the other existing 94 all passed in the CHG-024 CPU run. Preserve the earlier records as history, without inferring their unknown environments from the newer report.
- Full discovery contains 214 methods (190 previous + 24 contact), all Passed together on CPU in CHG-028. Earlier failed/targeted runs remain historical evidence and are not rewritten. Commands/resources/artifacts are in [verification contract 18](18-generic-verification.md) and contract 19.
- Other-device acceptance, earlier specialist reviews, and native parity for additional modules remain separate. Native generation, the four declared comparison cells, isolated-package TST-109, benchmark TST-310, and full CPU/RTX-3060 module regression have separate pass evidence.

## Generic backend matrix

| Requirements | Implementation scope | Implementation state | Verification state |
| --- | --- | --- | --- |
| NUM-001–008/010, BKE-013/014 | Units, rotations, 1D/2D tables, rigid-body dynamics, mass, atmosphere, coefficients, prescribed-speed propeller, controls, expressions and RK4 runtime. | Code written; active subsets documented in contract 13. | Declared CPU regression passed, CHG-024; sampled overflow coverage passed, CHG-025. Complete requirement sets are not accepted. |
| BKE-015 | Explicit atmosphere profile, offline native generator and comparator. | Code written; exporter unit-conversion access fix, CHG-030. | Profile/format tests Passed on CPU/CUDA, CHG-028/031. Native generation Passed, CHG-031; all four declared CPU/CUDA float32/float64 native cells Passed 12/12 metrics, CHG-032–034. |
| BKE-016–018 | Named continuous composition, actuator bank, point loads and thrust arrays. | Code written. | Declared CPU regression passed, CHG-024; sampled overflow fixture is separately tracked. |
| BKE-019 | 3D lookup and strict layered XML, including different grids. | Code and 22 test methods written. | TST-318/319: 22 passed on CPU, CHG-024. |
| BKE-020 | CounterRandom identity/counter/stream/episode streams using Philox4x32-10. | Code written, CHG-022. | TST-320: 8 passed on CPU, CHG-024. |
| BKE-021 | Steady/shear/cosine wind, OU memory and environment sampling. | Code written, CHG-022. | TST-321: 7 passed on CPU, CHG-024. |
| BKE-022 | Rotational point inflow, Mach and normalized rates. | Code written, CHG-022. | TST-322: 6 passed on CPU, CHG-024. |
| BKE-023 | Dynamic fixed-axis propeller, torque envelope and carrier inertia. | Code written, CHG-022. | TST-323: 8 passed on CPU, CHG-024. |
| BKE-024 | Sampled scheduling, state-space/PID/delay and nonlinear helpers. | Code written, CHG-022. | TST-324: 10 passed on CPU, CHG-024; TST-325: all 8 passed on CPU after fixture correction, CHG-025. Declared coverage passed; broader acceptance remains separate. |
| BKE-025 | Strict SI assembly, signal validation, reset-boundary parameters and combined checkpoints. | Code written, CHG-022. | TST-326/327: 19 passed on CPU, CHG-024. |
| BKE-026 | Euler initialization and attributed offline state/trim ingestion. | Code written, CHG-022. Native solving/conversion exporter not implemented. | TST-328: 8 passed on CPU, CHG-024; no trim-convergence claim. |
| BKE-027 | Batched signed planes with constant material/geometry translation and pure absolute-time queries. | Code written, CHG-026. | TST-330: 6 Passed on CPU, CHG-027. |
| BKE-028 | Unilateral point spring/damper, regularized friction, point kinematics and CG wrench transfer. | Code written, CHG-026; explicit penalty subset, no wheel/static-constraint solver. | TST-331: 9 Passed on CPU, CHG-027. |
| BKE-029 | Strict contact assembly, current CG/stage time, existing fault/reset/checkpoint lifecycle. | Code written, CHG-026. | TST-332: 9 Passed on CPU, CHG-027; full shared-package CPU regression Passed, CHG-028. |
| BKE-030 | Capacity/reserve, held actual flow, shortage and bounded cold refill for independent reservoirs. | Code written, CHG-035; no automatic routing/engine law. | TST-335: 8 Passed on CPU/CUDA, CHG-036/037. |
| BKE-031 | Dry-plus-fuel mass/CG/inertia and rates, co-moving momentum flux and moving-CG-label kinematics. | Code written, CHG-035; fixed distribution/location/specific inertia. | TST-336: 7 Passed on CPU/CUDA, CHG-036/037. |
| BKE-032 | Common fuel/rate state, stage mass provider, transactional lifecycle, readouts and strict fuel assembly. | Code written, CHG-035. | TST-337/338: 16 Passed plus full 245-method regression on CPU/CUDA, CHG-036/037; post-fuel native regression pending. |

Before CHG-035, 214 methods Passed on CPU in CHG-028 and CUDA/RTX 3060 in CHG-031. CHG-036/037 and CHG-044 establish all 245 methods passing together on CPU and the recorded CUDA device, including the 31 fuel methods. CHG-044 passed the post-fuel constant-mass native regression. Native fuel agreement remains a separate acceptance item.

## Later scope

Complete wheel/static-friction constraints, mesh/body collisions, slosh/fill-level geometry/arbitrary internal mass transfer/in-flight refueling/exhaust-relative momentum, global Earth coordinates/rotation, complete engine/FCS/XML coverage, Dryden/von Karman turbulence, rotor interference, compile and multi-GPU remain subsequent work. Aircraft-specific assets, task environments and the rsl-rl adapter are outside this backend increment.

Manual reviews TST-223/224 cover this ledger and implementation/verification contracts. Requirement/test links remain in [test.md](test.md); rationale and sources are in [changes.md](changes.md). The complete declared 214-method suite Passed on CPU and the recorded CUDA device, CHG-028/031. Native numerical, other-device, isolated or performance acceptance is not inferred. TST-329 failure reporting, selected success and full-suite CPU/CUDA artifacts are evidenced; other branches remain pending.

TST-225 covers CHG-026 contact scope, reference/reuse choices and script documentation, Pending user review. TST-329's contact selection and full-suite discovery/reporting are evidenced by CHG-027/028. Full shared-package CPU regression Passed; other runner/device branches remain pending. Earlier reports apply to their earlier runner/source snapshots. The assistant did not run verification.

## CUDA/native verification stage

| Acceptance | Scope | Current state |
| --- | --- | --- |
| TST-333 | Full current 245-method suite on cuda:0, strict no-fallback reporting | Passed: all 245 methods on NVIDIA GeForce RTX 3060, CHG-037; historical 214-method run retained, CHG-031 |
| TST-312 | Build/export fixed JSBSim v1.3.3 modules into attributed data | Passed after CHG-030 correction: successful helper build/export and final attributed reference JSON, CHG-031 |
| TST-313/334 CPU float64 | 12 native metrics on CPU | Passed: all 12, zero failed/nonfinite elements, CHG-032 |
| TST-313/334 CUDA float64 | Same 12 native metrics/reference on CUDA | Passed: all 12 on NVIDIA GeForce RTX 3060, zero failed/nonfinite elements, CHG-033 |
| TST-334 CPU float32 | Same reference, float32 tolerances | Passed: all 12, zero failed/nonfinite elements, CHG-034 |
| TST-334 CUDA float32 | Same reference, float32 tolerances | Passed: all 12 on NVIDIA GeForce RTX 3060, zero failed/nonfinite elements, CHG-034 |

TST-226 reviews the staged workflow and its limits, Pending user review. User execution establishes full CUDA module regression, corrected native generation with GNU 11.4.0 and CPU/CUDA float32/float64 agreement for the exported native subset. All planned execution cells of this stage Passed. Later-module/native, isolated installation, performance and manual acceptance remain separate. The assistant only read/copied artifacts and updated records.

The native table cells retain CHG-031–034 source snapshots. CHG-036/037 verify CHG-035's changed shared code and selectors with full CPU/CUDA success. CHG-044 adds a Passed post-fuel constant-mass native regression using the same reference. TST-227 manual review remains pending. CHG-037 also records the user's requested English commit scope.
