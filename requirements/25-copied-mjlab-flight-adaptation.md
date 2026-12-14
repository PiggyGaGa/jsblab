# Copied mjlab source adapted to the flight backend

Traceability: SCP-006–014/016/022/023, ENV-001–008/010/011/013/014,
RL-001–009/011/012, SIM-004–006/011, ARC-004–007/011/012,
BKE-012/023/025, APP-010, VAL-003/005/006/009,
TST-233/339–346/355/356/358–363 and CHG-060.

CHG-061 user evidence: all 26 CPU smoke functional methods Passed. The enclosing
shell run Failed its source-consistency guard because nine inactive robot files
were removed during execution. [Archived report](test-results/2026-12-13-mjlab-port-smoke.md).
A clean guard rerun and broader acceptance remain Pending user execution.
The assistant inspected and archived evidence only; no runtime checks were rerun.

CHG-082 relocates the current heading/turn tasks to
`tasks/basic_control/config/c172p`, with the shared environment factory and
task-local MDP modules. It reuses mjlab's family/configuration pattern and the
existing discovery/registry without changing task IDs or numeric contracts.
[Contract 28](28-task-organization.md) supersedes old live task paths; historical
source evidence remains unchanged. ENV-015–017, TST-393/394: manual review is
Planned and changed-source regression is Pending user execution.

## Source and reuse boundary

The user replaced the jsblab source tree with a full mjlab source copy.
The [pre-edit file digests](references/mjlab-copied-source-2026-12-13.sha256)
record that copy before namespace or backend edits. Its exact upstream commit
is not inferred from directory names. The adjacent `../mjlab` checkout
(`48d65491cc3de3a7cfa9963dcf8458e23798c1f5`) remains the architecture and workflow
reference. The earlier port used `thirdparty/mjlab` at
`447b0edb93844cc6ea25ff1a0aab8dd8ee173730`; those histories are distinct.

The port preserves copied Apache and BSD notices. Package attribution is in
`packages/jsblab/NOTICE.jsblab`; original Apache text remains in LICENSE.jsblab.
These files were formerly named `NOTICE.mjlab` and `LICENSE.mjlab`.
Imports and module paths use `jsblab`. Public configuration, manager term
construction, ordered dispatch, optional/null managers and standard runner
logging remain based on the copied source. A direct dependency on the complete
mjlab/MuJoCo/Warp stack would not provide the required tensor flight backend.

CHG-066 reconciles the subsequent source cleanup in
[contract 26](26-upstream-content-cleanup.md#post-terrain-source-cleanup-and-retention-decision-recorded-in-chg-066).
Articulated selectors/state/model-field adapters are removed; native flight
bindings and shared manager ordering remain. The user chose to retain optional
MuJoCo sensor/viewer implementations as future port references. They load on
demand behind the existing public exports; native flight rendering/sensing is
not claimed. TST-368 manual review and TST-369 import-boundary execution are
Planned. Historical passes do not accept these later edits automatically.

CHG-072 adds a separate native flight Viser display using the shared viewer
lifecycle and playback widgets; [contract 27](27-flight-viewer.md) records
VIS-001–004, TST-372–375 and Pending user execution. This does not port the
retained MuJoCo sensor/rendering bindings or provide sensor images.

| Audit finding | Reused functionality | Necessary flight adaptation |
| --- | --- | --- |
| Typed configuration / CLI | Copied RL model/algorithm/runner dataclasses; TrainConfig; task-first two-stage tyro parse and TYRO_FLAGS. | Environment configuration describes a flight scene and its backend clock, rather than a MuJoCo model or viewer. |
| Task dispatch | Copied registry, separate deep-copied train/play configuration and runner selection; copied task importer. | Register flight tasks. CHG-062/063 remove unrelated robot presets and remaining locomotion/imitation task packages. |
| Logs / checkpoints | Runner receives its real log directory, writes normal logger metrics, periodic `model_<iteration>.pt` and configuration snapshots. | Checkpoint info adds task/model identity. Flight run metadata records baseline fingerprints and actual versions. |
| Resume | Copied `get_checkpoint_path`, agent `resume/load_run/load_checkpoint`, runner save/load and common-step persistence. | Reject a different aircraft source/layout or task before loading weights. Recovery remains training-state only. |
| Play / export | Copied PlayConfig/task-first selection, checkpoint loading, inference policy and zero/random agents. | Bounded headless rollout serves acceptance. CHG-072 adds optional native flight Viser playback; interactive output is a separate session record. `policy_file`, steps, seed and headless JSON output retain their acceptance roles. |
| Environment / managers | Copied action term build/process/apply, event modes, command timers, curriculum/metrics/recorder lifecycle and result queries. | Flight scene/entity bindings, one native control-period call, candidate reset state, fault quarantine and pre-reset snapshots. |
| Rewards / termination | Copied global reward scaling, standard episode log keys, term queries and termination properties. | Buffer dtype follows the native runtime. Backend faults and the accepted episode/final-observation rules remain explicit. |
| Observation tools | Copied CircularBuffer, DelayBuffer, noise operations, group/history/delay configuration and processing order. | Keyed RNG hooks and numerical fault masks preserve flight reset/rollout guarantees. |

These implementations replace the former flat argparse configuration, direct
C172P script imports, `--resume RUN`, fixed `checkpoint.pt`, per-term
`scale_by_dt`, `reset_events`, `delay_steps`, `low/high` noise fields and the
reduced history buffer. New tests target the reused contracts rather than
keeping compatibility aliases for the removed framework alternatives.

## Physics ownership, action terms and reset

`jsbsim_torch.models.ConfiguredSimulation` is the only physics owner. Its
`SimulationConfig` performs all physics substeps for a held control input.
The environment calls it once per policy step. `cfg.decimation` and
`cfg.sim.dt` construct the native clock; an injected runtime must match the
batch, clock, dtype, device and seed. No Warp model, Torch/Warp bridge or
per-environment native JSBSim executor is used.

The flight SceneCfg retains `scene.num_envs` and an `entities` mapping.
The current backend binds one aircraft per environment, with a common topology
across the batch. Multiple interacting entities in one environment are not
silently emulated. EntityCfg defines shared initialization/control data and
the native-runtime factory seam. PistonAircraftCfg supplies the currently
supported naturally aspirated, fixed-pitch XML profile by delegating to the
existing backend builder. Other profiles implement that same factory seam
or inject a ConfiguredSimulation; the synthetic point-mass tests exercise
the latter without a piston model. Registry examples are data; generic scripts do not import an
aircraft-specific task or hardcode observation/action widths.

NamedControlActionCfg is a flight ActionTermCfg. The copied ActionManager
routes policy slices to it. The term resolves named runtime controls and maps
scalar or named scale/offset values into their declared widths. It uses the
copied regex utilities and clip configuration. Fixed controls belong to entity
configuration. Nonfinite inputs reach the backend fault path, including after
clipping; they are not silently turned into valid commands.

Reset events use the copied `func(env, env_ids, **params)` contract. They may
prepare `env.reset_state` and draw identity-keyed values through
`env.reset_uniform`. The native runtime validates and commits the candidate
before its episode keys advance. An explicit candidate can be supplied through
`reset(env_ids=..., options={"state": candidate})`; it overrides reset-state
events. Selected rows clear action/history/episode state and resample commands.
Unselected trajectories, observation histories and random streams stay intact.
Backend candidate validation is transactional; arbitrary side effects inside
user callback objects are not automatically rolled back.

The seed is chosen at construction. An injected runtime supplies its existing
seed when the environment configuration leaves it unset; an explicit mismatch
is rejected. Live reseeding of already constructed stochastic backend components
requires a new environment. Reset and wrapper seed APIs fail clearly for a
requested seed change rather than reporting a reseed that did not occur.

## Observations, RNG and timeout values

The copied observation pipeline remains compute, noise, clip, scale, delay and
history. Groups retain concatenate, history-shape and corruption options.
The CircularBuffer/DelayBuffer APIs remain the upstream APIs. Keyed sampling changes
only RNG draws: environment identity, physics tick, episode and stable term
stream identify samples. Bias, lag and noise streams are separated. Event and
command interval sampling uses the same backend keys; shared event timers use
the common environment clock. Outside a flight sampling scope, the ported
utility functions keep their ordinary Torch generator behavior.

The flight guard records nonfinite rows before clipping or buffering can hide
them. Sanitized observations reach the policy while the affected transition is
terminated. Explicit error/warning policies are respected. Final observations,
fault codes, action commands and reward/termination contributions are owned
snapshots before auto-reset. Returned rewards and observations remain stable
across later steps. `auto_reset=False` retains the copied manual-reset guard.

Reward and command phases retain mjlab's semantics: the completed transition
is scored against its previous command, then commands advance before the next
observation is generated. A read-only term validation pass detects current
flight observation faults before reward evaluation without advancing history.
Only the final observation computation advances delay/history. Keyed noise
is repeatable in both reads; observation callbacks must remain read-only as
required by the existing native contract. A fault introduced by a command or
step event after reward evaluation terminates the resulting next state, without
retroactively changing the already scored reward. TST-360 checks command/reward
phase ordering explicitly. Physics substep metrics still require a native hook.

RslRlVecEnvWrapper keeps copied TensorDict conversion, episode-counter bridging
and action-space metadata. The backend connection requires float32 for training.
It forwards the native truncation mask directly: the environment already
classifies finite task horizons as termination, while an explicit independent
truncation must still bootstrap under RL-005.
The accepted FinalObservationPPO public rollout hook remains unchanged: the
installed rsl-rl PPO timeout path otherwise uses the saved pre-step value.
TST-345 numerical and recurrent-state checks are retained with the new fixture;
this is an accepted RL-005 exception, not a new algorithm implementation.

## Training and headless play

The console entries are `train`, `play` and `list-envs`; the corresponding
`jsblab.scripts` modules are also valid. Select a registered task first.
The examples are `Jsblab-Heading-C172P` and `Jsblab-Turn-C172P`.
Task presets retain the existing 11-field JSBGym observation boundary,
three surface controls, STANDARD per-transition reward, 60 Hz physics,
5 Hz actions and 299-transition finite horizon. These are task choices.

Use mjlab's parameters: `--env.scene.num-envs`, `--agent.max-iterations`,
`--agent.num-steps-per-env`, `--agent.seed`, `--agent.save-interval`,
`--agent.resume`, `--agent.load-run`, `--agent.load-checkpoint`,
`--log-root`, `--agent.experiment-name`, `--agent.run-name` and `--gpu-ids`.
Booleans take explicit values; collection flags use Python collection syntax.
Log directories use the copied experiment/local-timestamp convention.
New runs refuse to overwrite an existing directory. Resume lookup occurs
before creating the new run directory, so the new empty directory cannot
shadow the source checkpoint.

The flight example uses the local TensorBoard logger as a task preset and
normal public runner APIs. Checkpoints include normal training state and the
common step counter. Source fingerprints are checked before actor/optimizer
load. Continuation starts fresh simulation episodes; full backend/RNG snapshot
recovery is not claimed. TorchScript export is written to `exported/policy.pt`.
Normal training no longer replaces the logger with a custom loss callback or
runs numerical assertions as part of its CLI.

Headless play uses the registry's play configuration and `--checkpoint-file`.
`--policy-file` loads an exported policy without constructing a training runner,
using adjacent `run.json` to check task/model identity. A task-specific recorder
uses the copied recorder hooks to accumulate flight error/tolerance metrics.
The generic play script does not assume an 11-field observation layout.
The flight-specific report checker compares matched policy and zero-agent
rollouts and enforces the declared improvement/fault criteria.
See [Get started](../docs/get-started.md) for complete commands.

## Dependency rationale and remaining envelope

Add direct dependencies used by the copied components: tyro, PrettyTable,
NumPy, PyYAML, typing-extensions and packaging. Reuse mjlab's `tyro>=1.0.1`
bound for its collection-parsing flags. The copied optional multi-GPU launcher
uses `torchrunx>=0.3.4` under the `distributed` extra. ONNX support uses the
`export` extra and lazy import; TorchScript needs neither extra. Lockfile
resolution records the actual package graph without installation or runtime
verification. No MuJoCo, Warp, Gymnasium or rendering dependency is added.

CHG-062–064 remove unrelated robot tasks and demonstrations, muscle/tendon/IK/
tactile specializations and the copied MuJoCo terrain subsystem/visualizer,
including its terrain reset callbacks; see the
[cleanup and retention map](26-upstream-content-cleanup.md). Control/motor,
camera/contact/raycast, MDP helper and viewer components with
concrete future flight uses remain in the tree. These reference bindings are
not registered flight capabilities and are not imported by normal flight
entry points.
Native `jsbsim_torch` ground/contact functionality and tests remain unchanged;
terrain-height sensing references do not depend on the deleted generator.
MuJoCo `model_fields` recomputation requests fail explicitly; flight parameter
updates must use the backend's validated parameter operations. Rendering and
sensor bindings require their own physical requirements. Per-physics-substep
metrics currently fail explicitly because the runtime owns its substep loop;
control-step metrics retain the copied manager behavior. Multi-GPU, ONNX,
additional aircraft profiles and performance acceptance need separate execution
evidence. Existing aircraft/model envelope restrictions continue to apply.

## User-run acceptance

Run `uv sync --locked --all-packages`, then use the
[verification guide](../tests/integration/README.md).

- `verify_mjlab_port.sh core`: 18 environment/PPO methods, three typed CLI and
  checkpoint-selection methods, and four XML/task methods. The environment
  group includes one small synthetic PPO update.
- `verify_mjlab_port.sh smoke`: core plus one real flight workflow method,
  with two short PPO updates, periodic checkpoints, actor/export comparisons,
  checkpoint/export playback, task mismatch rejection and one resumed update.
- `verify_milestone2.sh smoke|full`: existing backend/aircraft and native
  acceptance combined with the new train/play interface and baseline gate.
  The nested piston suite selects 27 aircraft methods; the four task methods
  now run in the port suite rather than depending on broad discovery.

Commands, resource estimates and output directories are supplied before user
execution. CHG-061 records 26 successful CPU functional methods and a failed
whole-run source guard; all broader or clean-rerun checks remain Pending user
execution. TST-233 remains manual review of actual source reuse and the
requirement attached to each adaptation. A passing numerical suite alone
would not establish that every copied mjlab feature has been adapted.
