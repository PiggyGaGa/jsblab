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
