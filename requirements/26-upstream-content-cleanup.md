# Upstream content cleanup

Traceability: SCP-008/011/012/014/022/023, ARC-005/006, RL-001,
TST-233/330–332/359/362/363/364–369, CHG-062–066.

## Selection rule

Remove copied content that serves only unrelated robot examples. Retain shared
functionality with a plausible flight use, even when it still needs a backend
adaptation. Retention does not declare that functionality supported by the
current flight runtime. Do not install graphics or robot dependencies to keep
these reference components executable.

References reviewed: `../mjlab/src/mjlab/tasks/{cartpole,manipulation,velocity,tracking}`,
`../mjlab/src/mjlab/scripts/export_scene.py` and
`../mjlab/src/mjlab/scripts/visualize_terrain.py`. The local copied-source
[inventory](references/mjlab-copied-source-2026-12-13.sha256) records provenance.
The minimal difference is removal of unrelated examples and their presets;
shared manager, configuration, registry and runner behavior remains reusable.

## First-pass removal (CHG-062)

Paths below are relative to `packages/jsblab/src/jsblab/`.

| Content | Reason |
| --- | --- |
| `tasks/cartpole/` | Cart-pole task, configuration and model are unrelated to flight. |
| `tasks/manipulation/` | Yam arm cube-lifting task, grasp observations/rewards and its runner/configuration have no planned flight use. |
| `tasks/velocity/config/` | G1 and Go1 robot presets, including their task registration and PPO settings. |
| `tasks/tracking/config/` | G1 motion-imitation presets and registration. |
| `tasks/velocity/velocity_env_cfg.py` | Legged-locomotion environment template. Shared command/MDP components are retained separately. |
| `tasks/tracking/tracking_env_cfg.py` | Humanoid motion-imitation environment template. Shared trajectory/reference components are retained separately. |
| `scripts/demo.py`, `scripts/demo_assets.py` | Humanoid cartwheel demo and download locations for robot weights/motion data. |
| `scripts/csv_to_npz.py` | G1-specific joint/motion conversion. General trajectory loading is retained elsewhere. |

These groups comprise **32 files**; their paths and pre-deletion hashes are in
the [deletion manifest](references/removed-mjlab-robot-content-2026-12-13.sha256).
The previously removed `asset_zoo/robots/` files are not counted again. Their
removal during the earlier smoke run remains recorded in CHG-061.

Remove G1/Go1/Yam aliases from `scripts/export_scene.py` and robot selection,
spawning, imports and state from `scripts/visualize_terrain.py`. CHG-062 initially
kept both tool sources for possible future use; CHG-064 removes the terrain
visualizer entirely. The scene exporter remains a reference, not a supported
flight entry point. Remove absent task names from the
discovery blacklist. CHG-063 below supersedes the initial decision to keep
velocity/tracking task packages outside discovery.

## Second-pass removal (CHG-063)

The first review kept entire directories based on their generic names. Source
inspection shows that their concrete tasks still depend on articulated robot
state, foot contacts, body anchors and joint-motion datasets. Remove those
implementations rather than imply that they provide aircraft velocity or
trajectory tracking. Flight tasks remain under `tasks/flight/`, using the
shared registry, managers and runner.

| Additional removal | Reason |
| --- | --- |
| Remaining `tasks/velocity/` | Foot air time/slip/clearance, upright posture, gait terrain curriculum and locomotion runner/configuration. The velocity command uses the old articulated Entity state. |
| Remaining `tasks/tracking/`, including `scripts/evaluate.py` | Humanoid motion loading, body-anchor and joint tracking, robot imitation export/evaluation. This is not the aircraft tracking task in `tasks/flight/`. |
| `envs/mdp/actions/differential_ik.py` | Mechanical arm end-effector inverse kinematics. |
| `envs/mdp/dr/tendon.py` and tendon action classes/exports | Articulated tendon control/randomization; no native flight tendon model is planned. |
| `sensor/tactile_sensor.py` and its exports/viewer branch | MuJoCo tactile-array sensor; retain camera, raycast and contact references for flight sensing/landing instead. |
| Built-in muscle classes, grouping entries, XML type detection and muscle spec builder | Muscle activation and force-length-velocity physiology have no flight requirement. |
| Six primitive terrain classes and presets: pyramid/inverted pyramid/open/random stairs, stepping stones, narrow beams | Footstep/balance courses; remove their ROUGH/STAIRS locomotion terrain sets and tool slider hints as well. |

This pass deletes **23 additional complete files** (55 across CHG-062/063),
plus the listed classes, functions and presets inside retained files. See the
[second deletion manifest](references/removed-mjlab-robot-content-second-pass-2026-12-13.sha256)
and [selected pre-edit source hashes](references/robot-content-partial-edits-2026-12-13.sha256).
Remove deleted package names from the discovery blacklist. The adjacent
upstream implementations of `actuator/builtin_actuator.py`,
`terrains/primitive_terrains.py` and `tasks/{velocity,tracking}/mdp/` support
this classification. Preserve their provenance and licenses for retained code.

## Terrain module removal (CHG-064)

The user explicitly requests removal of the copied MuJoCo terrain subsystem
while preserving native flight ground contact. Delete the entire
`packages/jsblab/src/jsblab/terrains/` directory (eight files including its README)
and `scripts/visualize_terrain.py`, nine additional files in total. The previous
generic-terrain retention decision is superseded. This subsystem builds MuJoCo
geometries/heightfields and is not connected to the native flight Scene or
ConfiguredSimulation. A possible future visualization requirement does not
justify keeping this unbound subsystem in the package.

The [deletion manifest](references/removed-jsblab-terrains-2026-12-13.sha256)
records paths and hashes before removal. Remove `randomize_terrain` and
`reset_root_state_from_flat_patches` from `envs/mdp/events.py`: they access the
removed terrain origin/level/type/patch API. Remove the obsolete terrain
curriculum example from the retained renderer documentation. Selected pre-edit
hashes are [recorded separately](references/terrain-reference-partial-edits-2026-12-13.sha256).

Keep `sensor/terrain_height_sensor.py`: it depends on the retained raycast
sensor, not `jsblab.terrains`. Generic references to terrain as physical ground
are not imports of the deleted module. Current flight sensing/rendering support
is unchanged; retaining this sensor reference does not declare a new native
sensor binding. There is no terrain console entry point or direct terrain-only
dependency in the active package metadata, so no dependency/lockfile change is
needed. Keep upstream checkouts, licenses and historical manifests/evidence.

Reference: `../mjlab/src/mjlab/terrains/terrain_entity.py`,
`terrain_generator.py`, `../mjlab/src/mjlab/scripts/visualize_terrain.py` and
`../mjlab/src/mjlab/envs/mdp/events.py`. The documented difference is omission
of MuJoCo-specific terrain generation and its reset callbacks, not a replacement
of shared managers or the native contact model.

Keep **all of `packages/jsbsim_torch/` unchanged**, including plane queries,
point-contact forces/friction, stage CG/time handling, assembly, fault/reset
behavior and verification tools/tests. TST-330–332 continue to own those
physical contracts. Removing `jsblab.terrains` does not remove native ground
contact or its acceptance criteria.

## Post-terrain source cleanup and retention decision (recorded in CHG-066)

The following source edits were performed in earlier user-authorized cleanup
turns while documentation updates were explicitly deferred. This review records
their current state; it does not perform additional runtime changes.

| Area | Removed or changed | Retained |
| --- | --- | --- |
| Actuators | MuJoCo builtin/XML/learned bindings, fused/builtin control writers, joint/site action adapters and old actuator DR callbacks. | Original pure-tensor PD torque, DC motor saturation, command/delay helpers and motor parameter conversions. |
| Sensors | Twelve articulated joint/tendon/actuator sensor registrations and corresponding object types/validation branches. | IMU/spatial, camera, raycast, height and contact reference implementations; contact-duration accounting remains useful for touchdown/liftoff. |
| Entity/simulation | Articulated EntityData, MuJoCo variant validation/compilation, Warp array proxies/model expansion and joint-dimension helpers. | Current flight Entity/PistonAircraftCfg/SimulationCfg; pure rigid-body velocity conversion and weighted instance allocation. |
| MDP | Legacy articulated state observations/rewards, reset/force/termination callbacks reading the removed EntityData, and eight direct MuJoCo model-field randomization modules. | Native flight task/action code; shared action/command observations, action-smoothing/alive/termination rewards, timeout/curriculum/metrics helpers, distributions/operations and pseudo-inertia tensor algebra. |
| Managers | Joint/tendon selectors and unused MuJoCo field registration/decorator/table. | Ordered action/observation/reward/termination/command/event/curriculum/metrics/recorder lifecycle, indexed reset and keyed timers. Legacy `model_fields` callbacks still fail explicitly. |
| Dead MuJoCo tools/resources | NaN dump/viewer tools, MJCF exporter, spec/config/XML serialization helpers and obsolete scene XML. | Native fault handling/snapshots, JSBSim XML loaders, assets and attribution. |
| Package imports/defaults | Sensor/viewer implementations become lazy exports; sensor-only annotation imports move under TYPE_CHECKING. W&B default project and viewer title become `jsblab`; empty articulated Entity compatibility fields and unused export imports are removed. | Existing optional class names, typing declarations, generic viewer/sensor interfaces and upstream provenance. |

The [post-terrain deletion manifest](references/post-terrain-cleanup-2026-12-13.sha256)
records **26 additional complete files** using the pre-edit temporary source
backups. Partial class/function removal is described above. This count excludes
earlier CHG-062–064 deletions and bytecode caches. The
[review source manifest](references/jsblab-review-source-2026-12-13.sha256)
records the resulting source/test/script and workspace metadata snapshot.

The user explicitly selected **retain optional MuJoCo sensor/viewer bindings
as future port references**. Keep these bindings, their original public names
(including the copied Viser scene alias), generic camera/image/video/geometry/
debug/metric tools, licenses and source notices. Retention does not imply that
MuJoCo drives flight dynamics or that flight rendering/sensing is already
adapted. Do not delete a source attribution or a useful reference solely
because it contains `mjlab` or `mujoco`. Common sensor/viewer base imports are
intended to avoid loading optional bindings; TST-369 runtime coverage is Planned.

## Retained content and purpose

CHG-082 moves the live heading/turn implementation from `tasks/flight/` to
`tasks/basic_control/`. References in earlier deletion manifests describe their
historical source snapshots. A new `tasks/tracking/` contains only a flight-task
scaffold; it does not restore the removed robot imitation implementation.
ENV-015–017 and TST-393/394 are defined in [contract 28](28-task-organization.md).

| Content | Potential use / boundary |
| --- | --- |
| `tasks/basic_control/`, registry and managers | Current aircraft heading/turn tasks and shared task lifecycle; relocated by CHG-082. No copied locomotion/imitation task package is restored. |
| Remaining `actuator/` pure control/motor, command/delay and saturation functions | Concrete future use for flight control-surface servos and electric motors. Old MuJoCo initialization/transmission wrappers are removed. |
| `jsbsim_torch` native ground/contact functionality and tests | Retain signed-plane queries and batched point-contact physics for aircraft ground interaction. The separate copied `jsblab/terrains/` subsystem is removed under CHG-064. |
| Remaining sensors and viewers | Future cameras, raycasts, landing contact and visualization; tactile-array sensor and its viewer hook are removed. Backend-specific references are not current flight capabilities. |
| Shared managers, MDP helpers, buffers, utilities and configuration | Reusable task lifecycle, randomization, observations, commands, logs and policies. |
| Entity data/variant pure helpers and current flight simulation configuration | Rigid-body velocity conversion and weighted instance allocation remain. Old articulated data, MuJoCo variant compilation and Warp simulation data/randomization modules are removed. |
| JSBSim aircraft/engine/system snapshots | General aircraft expansion, including models not registered as tasks yet. Preserve checksums and attribution. |
| Licenses, source manifests, historical logs and adjacent/third-party references | Required provenance and evidence. Historical robot names in these records must remain accurate. |

## Configuration and dependencies

The uv workspace still has two packages. The current package metadata exposes
only `train`, `play` and `list-envs`; no deleted example is a console entry point.
The active dependency list already excludes MuJoCo/Warp/rendering dependencies
and the removed demo's download helpers. Retain optional distributed launch and
ONNX export dependencies because they serve future flight workflows. No
dependency or lockfile change is necessary for this cleanup.

## Review and regression

- TST-368: Planned manual reconciliation of the post-terrain inventory,
  source provenance, retained optional binding decision and evidence scope.
- TST-369: Planned runtime import/export-boundary coverage for common sensor/
  viewer APIs without optional dependencies and lazy implementation selection.
  No executable test is introduced by this documentation review.
- TST-366: Planned manual review of the complete jsblab terrain deletion,
  obsolete event callbacks and imports, metadata, and unchanged native ground
  functionality/tests. Current revision checks are Pending user execution;
  use the targeted commands below. Historical checks retain their original
  source scope.
- TST-365: Planned manual second-pass source/export review. Check deleted robot
  task packages and evaluation script, muscle/tendon/IK/tactile code, removed
  stair/footstep classes and matching imports, presets and tool hints. Check
  that the retained flight components and test scope have concrete purposes.
- TST-364: Planned manual review of deletion scope, retained purposes, tool
  presets, dependency declarations and preserved provenance. No executable
  filename-existence test is added.
- TST-359/362: Pending user execution for the changed task discovery and CLI
  namespace boundary. TST-363 and the existing environment/task checks provide
  the flight workflow regression. Historical CHG-061 passes apply to that
  earlier snapshot; its overall source guard remains Failed.
- User-run command: `bash tests/integration/verify_mjlab_port.sh smoke`.
  Purpose: task discovery, environment/CLI assembly, a tiny CPU PPO run,
  continuation, export equality and unchanged-source guard. Planning estimate:
  1–5 minutes, CPU, up to roughly 3 GiB RAM, no GPU. Output:
  `outputs/mjlab-port/smoke.XXXXXX/` with logs, source manifests and `status.tsv`.
  Do not edit or delete source during execution.

The assistant has not run tests, project imports, training or numerical checks
for this cleanup. Static file/reference inspection is not runtime acceptance.

## Test and script scope audit

Inspect the actual imports and assertions rather than delete by filename:

| Test/script group | Decision and reason |
| --- | --- |
| `packages/jsblab/tests/test_env.py` | Keep native batch/manager/VecEnv, observation, timeout-value and PPO checks. No humanoid or locomotion fixture is used. |
| `tests/integration/test_{aircraft_xml,piston_aircraft,track_task,train_cli,ported_training}.py` | Keep aircraft loading, dynamics, heading/turn tasks, registry/CLI and flight PPO/continuation/export acceptance. Aircraft tracking is independent of the removed humanoid `tasks/tracking/`. |
| `tests/integration/verify_{mjlab_port,milestone1,milestone2,piston_aircraft}.sh` | Keep user-run flight/backend workflows. The mjlab port name denotes framework reuse, not a robot task suite. |
| `tests/integration/backend_isolation.py`, `check_tracking_reports.py` | Keep package independence and aircraft policy/baseline acceptance gates. |
| `packages/jsbsim_torch/tests/test_actuator_bank.py`, `test_controls.py` | Keep bounded batch actuator/servo dynamics, control rates and saturation (TST-307/316). |
| `packages/jsbsim_torch/tests/test_terrain.py`, `test_contact.py`, `test_contact_simulation.py` | Keep signed planes, ground-relative velocity, point-contact friction, CG moments and batched landing/contact faults/resets (TST-330–332). |
| `packages/jsbsim_torch/tests/test_effectors.py` | Keep arbitrary point forces, moment transfer and thrust arrays (TST-317). |
| Native reference/export tools and other backend tests | Keep reusable flight physics, CPU/CUDA and native numerical comparison acceptance. |
| Removed `tasks/tracking/scripts/evaluate.py` | Delete articulated motion-imitation evaluation along with its task/runner. No robot-only test file exists in the current project test directories. |
| `thirdparty/` and adjacent `../mjlab` test/example files | Keep upstream reference checkouts intact; they are not this project's test suite. |

No test or numerical script was executed during the audit. No new executable
test is added for source cleanup. Existing user-run smoke acceptance remains
Pending user execution for CHG-063, including the unchanged-source guard.

## User-run terrain-removal verification (CHG-064)

No new executable script is needed. Run from the repository root:

```sh
bash tests/integration/verify_mjlab_port.sh core

uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py \
  --module terrain contact contact_simulation --device cpu \
  --output-dir outputs/backend-tests/jsblab-terrain-removal-cpu
```

- Existing TST-359/362 and core regression: 25 methods cover flight discovery,
  CLI/registry, environment/task assembly, numerical/PPO contracts and the
  unchanged-source guard. Includes a tiny synthetic PPO update. Estimated
  CPU time 1–3 minutes, up to roughly 3 GiB RAM, no GPU. Logs, source manifests
  and `status.tsv`: `outputs/mjlab-port/core.XXXXXX/`.
- Existing TST-330–332: 24 methods verify preserved native terrain/contact
  behavior. Estimated CPU time 10–60 seconds, up to roughly 2 GiB RAM, no GPU.
  Logs, source records and `summary.json`:
  `outputs/backend-tests/jsblab-terrain-removal-cpu/`.

Estimates are planning allowances, not measurements for this revision. Both
commands must complete successfully with no failures/errors/skips; the port
source guard must also pass. Do not edit source during execution. Status:
**Pending user execution**. The assistant has not run tests, project imports,
training, numerical comparisons or benchmarks for CHG-064.
