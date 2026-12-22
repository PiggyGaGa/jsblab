# Task-family organization

Date: 2026-12-14 (Asia/Shanghai). Traceability: SCP-006/008/010–014/022/023,
ENV-001/005–008/013–017, APP-001–009, TST-393/394 and CHG-082.

The user approved reorganizing tasks and updating the README, then merged
attitude and flight-state control into the explicitly named `basic_control`
family. This change reorganizes existing behavior; it does not implement new
flight-control objectives or aircraft.

## Requirements

| ID | Requirement | Acceptance |
| --- | --- | --- |
| ENV-015 | Organize tasks by objective into basic_control, tracking, takeoff_landing, navigation and multi_agent. Put rate, attitude and basic flight-state control in one family. Future families have documented scaffold packages without task registrations. | TST-393 manual review; TST-394 registry/import regression. |
| ENV-016 | Reuse mjlab's family-level environment factory, task-local mdp and config/<aircraft> registration/env_cfgs/rl_cfg pattern. Keep aircraft constants out of shared task logic and physical assets in their owning packages. | TST-393 source mapping; TST-394 configuration isolation and generic entity binding. |
| ENV-017 | Preserve both C172P task IDs, experiment names, control/observation/reward/reset/termination semantics, clock, PPO settings and report schema through relocation. Keep discovery/registry and train/play/resume/export entry points unchanged. | Existing TST-355/356/359–363 through TST-394; historical passes do not accept the relocated source automatically. |
| ENV-018 | Provide a shared batched flight reset event for configurable NED, attitude and speed offsets. Preserve fixed baselines, explicit reset states and row-local reproducibility. Register the C172P recovery example separately. | TST-406/407, CHG-093. |

### Flight reset variation (CHG-093)

Adapt the copied `envs/mdp/events.py` and `reset_root_state_uniform` from
`thirdparty/mjlab/src/mjlab/envs/mdp/events.py`, also reviewed in
`../mjlab/src/mjlab/envs/mdp/events.py`. Keep reset-mode event registration,
per-axis uniform bounds and offsets from the default state. Native reset owns
an ordered candidate batch. Sample through `reset_uniform` with a dedicated
stream and per-environment episode keys before the runtime commits the rows.
Apply NED metres, Euler increments in radians for near-level flight and a
positive body-velocity multiplier. This preserves the velocity direction
and the existing angular-rate, shaft, fuel and control initialization.
No scene spacing enters the flight dynamics.

`Jsblab-Heading-Random-C172P` uses the nominal 50 m/s trim solution with
altitude ±30 m, roll ±10°, pitch ±3°, heading ±15° and speed scale 0.96–1.04.
The 5,000 ft and 270° ground-track command stays fixed. These are example
training ranges. They do not define a validated recovery envelope. See
[verification and resources](27-flight-viewer.md#parallel-aircraft-display-chg-093).

## Classification and reuse

Basic control follows rate, attitude or flight-state commands. Tracking follows
supplied spatial/time references; navigation selects destinations or routes.
Takeoff/landing introduces flight-phase objectives, while multi_agent requires
interactions in a shared world. Scenario conditions and controller algorithms
are configuration dimensions rather than parallel top-level family trees.

Reference sources in the adjacent mjlab checkout:

- `../mjlab/src/mjlab/tasks/velocity/velocity_env_cfg.py`: shared environment factory.
- `../mjlab/src/mjlab/tasks/velocity/mdp/`: task-specific terms.
- `../mjlab/src/mjlab/tasks/velocity/config/go1/{__init__,env_cfgs,rl_cfg}.py`:
  per-model variants, registration and agent settings.
- `../mjlab/src/mjlab/tasks/__init__.py`: recursive discovery with the existing
  mdp blacklist; `tasks/registry.py`: configuration registration and copying.

Reuse this structure and the existing importer/registry without a new discovery
system. Flight-specific adaptation consists of the objective families and the
existing native-flight terms. No robot plant/terrain logic is introduced.

## Source mapping

| Previous source | New owner |
| --- | --- |
| `tasks/flight/config.py::track_env_cfg` | `tasks/basic_control/basic_control_env_cfg.py` |
| `tasks/flight/config.py::c172p_cfg` | `tasks/basic_control/config/c172p/env_cfgs.py` |
| `tasks/flight/config.py::track_rl_cfg` | `tasks/basic_control/config/c172p/rl_cfg.py` |
| `tasks/flight/__init__.py` registration | `tasks/basic_control/config/c172p/__init__.py` |
| Command classes in `tasks/flight/mdp.py` | `basic_control/mdp/commands.py` |
| Angle/observation helpers | `basic_control/mdp/observations.py` |
| Reward functions and altitude limit | `basic_control/mdp/rewards.py` and `terminations.py` |
| Randomized initial heading | `basic_control/mdp/events.py` |
| Evaluation recorder | `basic_control/mdp/metrics.py` |

The [pre-edit source digests](references/task-layout-2026-12-14.sha256) record
the three old source files. Existing imports in environment/task tests move to
the canonical basic_control MDP exports. No old-package alias or duplicate
registration is introduced. Historical audit/source paths remain historical;
the superseding live location is this mapping.

Checkpoint/export entry points reconstruct tasks from the registry and validate
task/model IDs, rather than importing old task function paths from env.yaml.
Those IDs, aircraft data and policy dimensions are preserved by this edit.
New configuration snapshots naturally contain new Python module paths; replay
or continuation compatibility is still Pending user execution, not newly Passed.

## User-run verification

Run from the repository root. The assistant does not run these commands.

For a focused configuration/task check without PPO training:

```sh
uv run --locked --package jsblab -m unittest discover \
  -s tests/integration -p 'test_train_cli.py' -v
uv run --locked --package jsblab -m unittest discover \
  -s tests/integration -p 'test_track_task.py' -v
```

Purpose: automatic per-aircraft discovery, typed CLI, train/play configuration
isolation, generic task-factory binding, experiment/checkpoint conventions,
the existing observation/reward/angle expectations, C172P stepping and selective
turn reset. These run three CLI and four XML/task methods. Planning estimate:
5–30 seconds after dependency setup, CPU only, up to 2 GiB RAM; output goes to
the terminal. These are estimates, not measurements of the reorganized source.

For the existing recorded core regression:

```sh
bash tests/integration/verify_mjlab_port.sh core
```

This runs 25 existing methods, including environment/scheduler/VecEnv checks and
one tiny synthetic PPO update. Planning estimate: 10–60 seconds, CPU, up to
2 GiB RAM. Evidence goes to `outputs/mjlab-port/core.<suffix>/` with source
manifests, per-group logs and status.tsv. A source-consistency guard detects
changes made while the checks run.

Optional broader workflow regression:

```sh
bash tests/integration/verify_mjlab_port.sh smoke
```

This adds a real flight workflow with two PPO updates, checkpoint/export
inference and one resumed update, using temporary run artifacts. Planning
estimate: 1–5 minutes, CPU, up to 3 GiB RAM; evidence goes to
`outputs/mjlab-port/smoke.<suffix>/`. It does not establish old trained-policy
quality; retain historical reports and use matched evaluation when checking a
previous experiment.

TST-393 manual review is Planned. TST-394 and the relocated runtime regressions
are Pending user execution. No new numerical thresholds or executable test
files are introduced; existing tests and the existing user runner are updated.

## Task guides (CHG-105)

SCP-024 requires one English `docs/tasks/<registered-task-id>.md` and a
[task index](../docs/tasks/README.md) entry with each new registration.
Keep the guide current with the task and follow the [template](../docs/tasks/TEMPLATE.md).
Each guide covers the objective and start, ordered inputs and outputs,
domain randomization ranges and disabled options, reward terms, optimizer
losses, training termination conditions and post-reset state. Distinguish
episode termination, training run stopping criteria, and play session limits.
Include runnable training, baseline play and trained play examples.

TST-422 is a manual review. On 2026-12-21 the four registered C172P IDs and
experiment names in `tasks/basic_control/config/c172p/__init__.py` were
compared with the index and guides. Reviewed inputs, controls, randomization,
rewards and strict height limits against the task configuration and MDP terms.
Reviewed episode handling, PPO defaults, update budget, CLI flags and run
paths against the environment, runner and scripts. This covers documentation
only. It gives no execution evidence for the example commands.

## Task termination by mode (CHG-106)

ENV-020 extends ENV-019 and SCP-024. Register separate `env_cfg` and
`play_env_cfg` instances per task. Reuse the existing registry, configuration
types and termination manager. The reference in both `../mjlab/src/mjlab/`
and `thirdparty/mjlab/src/mjlab/` is `tasks/velocity/config/g1/__init__.py`
with `env_cfgs.py` in the same directory. Both call a shared task factory
separately with and without `play=True`. No new manager or registry is needed.

Each basic-control registration supplies two fresh dictionaries of
`TerminationTermCfg` terms. The shared factory uses its defaults only when
no dictionary is supplied. An empty dictionary disables all task terms.
Keep the 1,000 ft strict height threshold for both modes of all four
examples. Each mode can set its own threshold, term list and duration.
The training default is 299 control steps. Play defaults to no time limit.
ENV-019 represents the absent horizon explicitly as `None` instead of the
G1 example's very long duration. The flight environment owns the optional
time limit and non-disableable physics and observation faults. The play CLI
can override the duration and clear task terms for one session. Retain
training and play reset distributions, observations and actions. Document
both modes and the reset state in each [guide](../docs/tasks/README.md).

TST-423 checks the four registered pairs, independent term dictionaries,
changed thresholds, empty task terms, default continuous play, per-row
height resets and an explicit horizon with no task terms. Run from the
repository root on CPU. Allow approximately 10–60 seconds and up to 3 GiB
RAM with cached dependencies. The command writes to the terminal and the
log below. The existing viewer suite also includes these checks.

```bash
set -o pipefail
mkdir -p outputs/flight-viewer
uv run --locked --package jsblab -m unittest discover \
  -s tests/integration -p test_flight_reset.py -v 2>&1 | tee outputs/flight-viewer/task-termination.log
```
