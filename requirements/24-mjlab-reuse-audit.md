# mjlab functionality reuse audit

CHG-060 follow-up: the user replaced the implementation with a copied mjlab
tree. [Contract 25](25-copied-mjlab-flight-adaptation.md) maps the eight findings
to retained source and minimal flight adaptations. Implementation is prepared;
TST-233 manual review and changed-runtime checks are Pending user execution.
The original findings below remain the pre-replacement audit record.

Date: 2026-12-13. Traceability: SCP-008/011/012/013/014/022/023,
ENV-001/003/005–007, RL-001/006–009/011, ARC-005/006/011,
TST-233 and CHG-059.

This is a static source review of the current jsblab worktree. No imports,
tests, training, inference, benchmarks or numerical comparisons were executed.
The findings describe implementation and interface differences, not newly
reproduced runtime failures. Remediation is Planned. This review does not
establish acceptance of CHG-058 or change earlier verification evidence.

## Reuse rule

Reuse mjlab's applicable functionality, configuration structure, public
interfaces and lifecycle. Matching parameter spellings is insufficient.
Port reusable source with its license and provenance when importing mjlab
would bring unrelated MuJoCo/Warp initialization and dependencies. Keep the
ported behavior intact wherever the flight backend does not require a change.
Dependency minimization alone does not justify replacing an applicable mature
component with another custom implementation.

A change must identify the JSBSim/backend requirement that prevents direct
reuse and the smallest adaptation that satisfies it. Missing optional
functionality is not automatically a defect, but a reduced implementation
must not become a competing generic framework interface. Existing accepted
numerical and reset semantics must be preserved during remediation.

## References and scope

The primary reference is the adjacent `../mjlab` checkout, HEAD
`48d65491cc3de3a7cfa9963dcf8458e23798c1f5`. Git reported no local changes
for the audited train/play, registry, RL, manager, environment, buffer,
noise and filesystem utility paths. This identifies the inspected source,
not an installation pin or a requirement to track every local mjlab extension.
Robot-specific, rendering, 3DGS and legacy checkpoint migration branches
are not flight requirements by default.

The initial port used `thirdparty/mjlab`, HEAD
`447b0edb93844cc6ea25ff1a0aab8dd8ee173730`, as recorded in
[contract 22](22-jsblab-environment.md#port-source). These references must
not be treated as interchangeable. A later port should record the exact
source for each file and retain `packages/jsblab/LICENSE.jsblab` (formerly
`LICENSE.mjlab`) and notices.

Reviewed local implementations: all Python implementation files under
`jsblab/scripts`, `rl`, `envs`, `managers`, `utils/buffers`, `utils/noise`,
the tracking task and aircraft catalog. The backend boundary was reviewed
through their imports and calls; this is not a new physics implementation audit.

## Findings and required direction

### 1. Training configuration and CLI are custom replacements — high priority

Evidence: [train.py](../packages/jsblab/src/jsblab/scripts/train.py),
`ppo_config`, `build_parser` and `main`. PPO model and algorithm values are
embedded in the script. Dotted argparse options map into a flat Namespace;
there is no reusable `TrainConfig(env, agent)` or runner configuration class.

mjlab source: `../mjlab/src/mjlab/scripts/train.py`, `TrainConfig` and `main`;
`../mjlab/src/mjlab/rl/config.py`, model, algorithm and runner dataclasses;
`../mjlab/src/mjlab/__init__.py`, `TYRO_FLAGS`.

Required direction: port the applicable typed configuration and task-driven
CLI workflow, including its parsing behavior. Put flight training presets in
task configuration. Reuse the parser library used by that workflow if needed;
adding one necessary dependency is preferable to maintaining a replacement.
Flight presets may change network sizes and sampling budgets as task data.
The CHG-058 argparse change only aligns a subset of names and defaults.

### 2. Task selection bypasses the registry — high priority

Evidence: both scripts import `tasks.track` directly. Training always builds
`C172P_TRACK`; inference reconstructs `TrackTask` from a custom JSON record.
[tasks/__init__.py](../packages/jsblab/src/jsblab/tasks/__init__.py) exports
one factory but does not register tasks. `--random-turn` is a script-level
switch for another task variant.

mjlab source: `../mjlab/src/mjlab/tasks/registry.py`, registration, deep-copy
configuration loading, separate training/play configurations and runner lookup.

Required direction: port this small registry and its task-first dispatch.
Register flight task configurations and presets as data. Use one assembly path
for training and play/evaluation, with backend construction as the flight hook.
The aircraft XML catalog serves a different purpose and does not replace the
task registry.

### 3. Standard runner logging and periodic checkpointing are bypassed — high priority

Evidence: `train.py` constructs `OnPolicyRunner(adapter, cfg, device=...)`
without `log_dir`, adds its own loss callback, and explicitly saves
`checkpoint.pt` after `learn`. There is no configured save interval or standard
runner log setup in that call path.

mjlab source: `scripts/train.py`, runner construction with `str(log_dir)`,
configuration snapshots and `add_git_repo_to_log`; `rl/config.py`,
`save_interval`, `logger` and related settings.

Supporting installed source, read without importing:
`.venv/lib/python3.10/site-packages/rsl_rl/runners/on_policy_runner.py`
passes the optional directory to its Logger and guards periodic
`model_<iteration>.pt` saves on `logger.writer is not None`.
`rsl_rl/utils/logger.py` only initializes that writer when a log directory
is supplied and logging is enabled. Thus creating a directory in jsblab alone
does not enable the standard logger or periodic saves. An interrupted run can
miss the final explicit checkpoint.

Required direction: reuse the mjlab/rsl-rl logging, iteration checkpoint and
configuration-recording workflow. Add aircraft source fingerprints alongside
those records. Keep export validation as an acceptance check rather than
replacing normal training logging with a custom summary callback.

### 4. Resume and checkpoint naming use a separate convention — high priority

Evidence: `train.py` has `--resume RUN`, requires `run.json`, and selects the
literal `RUN/checkpoint.pt`. It has no agent resume/load-run/load-checkpoint
configuration or reusable checkpoint resolver.

mjlab source: `rl/config.py`, `resume`, `load_run`, `load_checkpoint`;
`scripts/train.py`, local resume resolution;
`utils/os.py`, `get_checkpoint_path`.

Required direction: port checkpoint discovery and the agent configuration
semantics, using the standard `model_<iteration>.pt` files. Preserve model
fingerprint checks as a flight-specific compatibility guard. Explicitly retain
the current training-state recovery boundary unless a separately specified
backend snapshot/RNG recovery capability is implemented. Do not copy unrelated
legacy model migrations just to match a runner file.

### 5. Playback and exported-policy evaluation are conflated — medium priority

Evidence: [infer.py](../packages/jsblab/src/jsblab/scripts/infer.py) defines
another CLI, requires `run.json` plus `policy.pt`, reconstructs one concrete
task, and includes task acceptance thresholds. There is no checkpoint-based
play workflow over the task registry.

mjlab source: `scripts/play.py`, `PlayConfig`, `run_play`, registered play
configuration, `checkpoint_file` and the runner's inference policy.

Required direction: reuse the applicable play/checkpoint workflow. Keep the
standalone TorchScript loading and flight metrics needed by RL-009 and
VAL-005 as an explicit export/evaluation path sharing registered task assembly.
Headless flight execution justifies omitting MuJoCo viewers; it does not
require another generic configuration and task-loading system. Renaming a
file alone would not solve this finding.

### 6. Environment and manager interfaces were narrowed or changed — medium priority

Evidence: [environment configuration](../packages/jsblab/src/jsblab/envs/manager_based_rl_env.py)
uses a mandatory step-count horizon and `reset_events`; it lacks the reference
environment's `events` configuration and common step counter. Its clock is
supplied by the runtime. EventManager only accepts `ResetContext` callbacks;
ActionManager directly owns a particular affine control mapping. The reference
uses event modes and action term `build`/`process_actions`/`apply_actions` hooks.
RewardManager and TerminationManager return new tuples instead of retaining
the reference result properties and query interfaces. Tracking targets are
computed inside task closures rather than through a command term.

mjlab sources: `envs/manager_based_rl_env.py`; `managers/{manager_base,
action_manager,event_manager,command_manager,reward_manager,termination_manager}.py`.

Required direction: retain shared configuration, scheduling and aggregation
interfaces. Implement named JSBSim controls as an action term and flight reset
operations as event terms. Keep backend state transactions and per-row fault
handling at the flight boundary. Adapt the runtime clock through configuration
without creating a second source of truth. Missing command/curriculum support
is expansion work, but closure-based task state must not replace the existing
manager extension mechanism as the permanent framework design.

### 7. Reward configuration and episode metrics introduce unnecessary conventions — medium priority

Evidence: [reward_manager.py](../packages/jsblab/src/jsblab/managers/reward_manager.py)
adds per-term `scale_by_dt` and returns raw per-row episode totals under
`/episode/reward/...`. mjlab supplies environment-level `scale_rewards_by_dt`,
`term_rewards` and standard reduced `Episode_Reward/...` statistics.

Required direction: reuse reference reward aggregation, query and logging
behavior. The JSBGym STANDARD reward needs per-transition values, but its
current uniform scaling choice is representable by the existing environment
flag. A distinct per-term scaling interface needs a specific requirement;
this task does not justify it. Preserve the numerical reward definition.

### 8. History, delay and noise helpers were substantially rewritten — medium priority

Evidence: the [CircularBuffer](../packages/jsblab/src/jsblab/utils/buffers/circular_buffer.py)
has a reduced API and a custom `oldest_frames` accessor. The reference already
supports chronological history, per-row reset and `backfill`.
ObservationTermCfg replaces the reference delay configuration with
`delay_steps`. UniformNoiseCfg renames `n_min/n_max` to `low/high` and drops
the common noise operation interface.

mjlab sources: `utils/buffers/circular_buffer.py`, `delay_buffer.py`;
`managers/observation_manager.py`; `utils/noise/noise_cfg.py`.

Required direction: reuse the existing buffers, configuration fields and
processing order. Identity/episode-keyed random draws have an explicit existing
simulation contract; isolate that adaptation in sampling hooks. It does not
justify renaming noise bounds or rewriting history storage. Preserve owned
observation snapshots and selective-reset behavior required by the current
rollout contract.

## Adaptations with an identifiable requirement

These are not findings of unjustified duplication:

- The standalone batched JSBSim physics backend, SI conversion, flight model
  XML and source fingerprints: SCP-014/015/017 and BKE contracts. mjlab's
  MuJoCo state and entity bindings cannot supply these semantics.
- Named aerodynamic/propulsion controls, FlightState reset candidates,
  runtime-owned physics substeps and fault-code quarantine: backend and
  ENV/SIM contracts. Their bindings belong behind reusable manager interfaces.
- The thin TensorDict VecEnv bridge: SCP-013 and RL-003/004. Preserve its
  source-port basis while adapting the flight environment and stable snapshots.
- CounterRandom hooks: SIM-006 and the documented identity/episode semantics.
  Keep this requirement while restoring compatible noise/event interfaces.
- Final pre-reset observations and the timeout correction: RL-005 and
  [the accepted value-target contract](23-generic-milestone.md#ppo-timeout-value-target).
  The installed PPO source uses stored pre-step values for `time_outs`.
  This is a generic RL contract exception, not a JSBSim physics difference;
  keep it isolated through the public hook and separately reviewed. Do not
  remove an accepted numerical guarantee merely to make files identical.
- Aircraft observations, reward formulas and evaluation units: task data and
  flight MDP terms. They do not justify replacing task selection or logging.

## Remediation sequence and manual acceptance

1. Port the applicable typed RL configuration, task registry and train/play
   workflow with license/provenance. Restore standard logging, periodic
   checkpoints and resume selection together. Update callers and documentation.
2. Restore manager configuration and lifecycle interfaces, supplying flight
   action/event/command terms and the backend runtime adapter. Preserve existing
   physics, finite-horizon, reset and final-observation acceptance criteria.
3. Reuse history/delay/noise components, adapting random sampling and owned
   snapshots only where their recorded requirements demand it.

TST-233 manually reviews every finding against its source pair and requires a
port-versus-adaptation record for each remediation. Status: Planned; pending
user review and implementation. This audit adds no executable test. Any later
code change must supply affected checks, purpose, commands, resource estimates
and output paths before user execution. Existing TST-339–346/356/358/359 cover
behavioral contracts to retain, not proof that framework functionality was reused.
