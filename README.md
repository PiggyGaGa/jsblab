# jsblab

PyTorch batched flight dynamics and reinforcement-learning environments for UAVs.

The project aims to bring JSBSim flight-dynamics capabilities into tensor-based CPU/GPU simulation and connect reusable flight tasks to rsl-rl. Its intended workflow spans physical model construction, parallel sampling, training, evaluation and policy export for multiple aircraft configurations.

Generic components come before aircraft-specific assets. Generality means reusable model and task interfaces, with explicit physical envelopes and acceptance criteria. It does not imply a single policy works on every UAV or that every JSBSim feature is compatible.

Implementation progress and verification evidence are maintained separately in [requirements/implementation-status.md](requirements/implementation-status.md), [the test index](requirements/test.md) and [the change log](requirements/changes.md).

## Get started

Start with the [setup, training and inference guide](docs/get-started.md). The [documentation index](docs/README.md) links to usage and repository-layout guides; [requirements](requirements/README.md) define the architecture and acceptance criteria.

Run these commands from the repository root with uv installed:

```sh
uv sync --locked --all-packages
```

### Quick workflow validation (CPU)

Use this small budget to check training, checkpoint inference and continuation. It is a workflow example, not a policy-convergence experiment. No GPU is needed; allow a few minutes and up to roughly 3 GiB RAM as planning estimates, excluding dependency downloads.

Train an rsl-rl PPO policy on the C172P altitude and ground-track example:

```sh
uv run --locked --package jsblab train Jsblab-Heading-C172P \
  --agent.run-name quickstart --gpu-ids None --env.scene.num-envs 8 \
  --agent.max-iterations 2 --agent.num-steps-per-env 4 --agent.seed 0
```

This small budget illustrates the headless workflow; it does not establish policy convergence. Following mjlab, training prints and creates `logs/rsl_rl/c172p_track/<timestamp>_quickstart/`, saving configuration snapshots, `model_<iteration>.pt` checkpoints, normal runner logs and `exported/policy.pt`. Use `--log-root`, `--agent.experiment-name` and `--agent.run-name` to configure the directory.

Play the checkpoint. Replace `<timestamp>` below with the timestamp in the printed training directory:

```sh
JSBLAB_QUICK_RUN_DIR="logs/rsl_rl/c172p_track/<timestamp>_quickstart"
uv run --locked --package jsblab play Jsblab-Heading-C172P \
  --checkpoint-file "$JSBLAB_QUICK_RUN_DIR/model_1.pt" \
  --device cpu --num-envs 4 --steps 8 --seed 100 \
  --output "$JSBLAB_QUICK_RUN_DIR/evaluation.json"
```

Play prints metrics and writes `evaluation.json`; flight execution is headless by default. Use `--policy-file "$JSBLAB_QUICK_RUN_DIR/exported/policy.pt"` instead of `--checkpoint-file` for exported-policy inference. Eight steps check execution, not full-episode tracking quality.

Resume the quick run for **two additional updates**, using the same task, batch size, rollout length and seed. Replace `<timestamp>` in `--agent.load-run` with the source run's timestamp:

```sh
uv run --locked --package jsblab train Jsblab-Heading-C172P \
  --gpu-ids None --env.scene.num-envs 8 \
  --agent.resume True --agent.load-run '<timestamp>_quickstart' \
  --agent.load-checkpoint 'model_1.pt' \
  --agent.max-iterations 2 --agent.num-steps-per-env 4 \
  --agent.seed 0 --agent.run-name quickstart_resumed
```

This creates a new timestamped run ending in `_quickstart_resumed`, leaving the source run intact. Its final checkpoint is `model_3.pt`.

### Interactive flight viewer

Use the optional Viser browser viewer for a 3D aircraft, trajectory and mjlab-style
pause, single-step, reset and speed controls:

```sh
uv run --locked --package jsblab --extra viewer play Jsblab-Heading-C172P \
  --agent zero --viewer viser --device cpu --num-envs 2 --steps 2990
```

Open the URL printed by Viser; playback starts paused. Select a checkpoint or
export using the existing `--checkpoint-file` / `--policy-file` arguments.
See [flight viewer setup, controls and user-run verification](docs/flight-viewer.md).
Keep `--viewer none` (the default) for matched JSON policy/baseline evaluation;
interactive `--output` writes a separate session record.

The common flight panel displays aircraft state, referenced heights, air/ground
velocity, control processing, environment, mass and available subsystem readings.
Flight-state history reuses mjlab's plotter. Task goals/rewards are outside this
panel; unavailable physical feedback is shown as N/A.

The 3D viewport defaults to a fixed-centre Attitude display. Independent Plotly
panels show actual 2D East–North and 3D East–North–local-up flight paths; the
viewer extra installs Viser and Plotly. Attribute time-series curves are on the
auxiliary History page. Native read-only controls, bounded command sliders and
known-capacity energy bars provide current readouts. See the viewer guide for
native plot navigation, refresh limits and reset/clear behavior.

### Milestone 2 training (single CUDA GPU)

Use a larger budget for learning altitude and ground-track control. This example requires one available CUDA GPU and collects 1,843,200 transitions: 256 environments × 24 rollout steps × 300 PPO updates. The budget is a starting point for a training experiment, not a guarantee of convergence or completion of all milestone acceptance criteria.

```sh
uv run --locked --package jsblab train Jsblab-Heading-C172P \
  --gpu-ids '[0]' --env.scene.num-envs 256 \
  --agent.max-iterations 300 --agent.num-steps-per-env 24 \
  --agent.seed 42 --agent.run-name milestone2
```

Training prints `logs/rsl_rl/c172p_track/<timestamp>_milestone2/`. Check `run.json` for the actual device; GPU selection respects the shell's `CUDA_VISIBLE_DEVICES`. Initial planning allowances are tens of minutes to several hours, roughly 1–3 GiB VRAM and up to 4 GiB host RAM; these are estimates, not measured performance guarantees.

After a fresh 300-update run completes, evaluate its final checkpoint over the task's full 299-step horizon. Replace `<timestamp>` with the printed training timestamp:

```sh
JSBLAB_RUN_DIR="logs/rsl_rl/c172p_track/<timestamp>_milestone2"
uv run --locked --package jsblab play Jsblab-Heading-C172P \
  --checkpoint-file "$JSBLAB_RUN_DIR/model_299.pt" \
  --device cuda:0 --num-envs 16 --steps 299 --seed 100 \
  --output "$JSBLAB_RUN_DIR/evaluation.json"
```

The evaluation seed is held out from training. The report includes reward, numerical faults, altitude/track errors, tolerance fraction and altitude-limit terminations. Evaluate tracking quality against the milestone criteria and a matched baseline; a successful training process alone does not establish policy quality. Allow a few minutes for each evaluation as a planning estimate; it uses the selected CUDA device and a smaller batch than training.

To infer with the exported TorchScript policy instead of a training checkpoint:

```sh
uv run --locked --package jsblab play Jsblab-Heading-C172P \
  --policy-file "$JSBLAB_RUN_DIR/exported/policy.pt" \
  --device cuda:0 --num-envs 16 --steps 299 --seed 100 \
  --output "$JSBLAB_RUN_DIR/export-evaluation.json"
```

Keep `exported/policy.pt` under its original run directory with `run.json`; inference validates the task and backend model identity. Use one of `--checkpoint-file` or `--policy-file` per command.

Resume the completed 300-update run for **300 additional updates**. Replace `<timestamp>` in `--agent.load-run` with the source run's timestamp:

```sh
uv run --locked --package jsblab train Jsblab-Heading-C172P \
  --gpu-ids '[0]' --env.scene.num-envs 256 \
  --agent.resume True --agent.load-run '<timestamp>_milestone2' \
  --agent.load-checkpoint 'model_299.pt' \
  --agent.max-iterations 300 --agent.num-steps-per-env 24 \
  --agent.seed 42 --agent.run-name milestone2_resumed
```

`--agent.max-iterations` is the number of additional updates when resuming. This example starts at iteration 300 and finishes at 599, saving `model_599.pt` and a fresh `exported/policy.pt` in the new `_milestone2_resumed` run. For an interrupted run, select an actual saved checkpoint and adjust the expected final iteration accordingly. A resumed run with this budget has approximately the same resource allowance as the initial run.

Resume restores policy/value networks, optimizer, observation normalization, learning iteration and the environment common step counter. It starts fresh simulation episodes; it does not restore an exact simulator/RNG trajectory. Keep the task, aircraft/model configuration and agent architecture compatible. Run matching uses the same log root and experiment group as the source run; repeat custom `--log-root` and `--agent.experiment-name` values if used.

### Run outputs and task selection

| Output inside each timestamped run | Purpose |
| --- | --- |
| `model_<iteration>.pt` | Periodic and final training checkpoints; the default save interval is 50 updates. |
| `exported/policy.pt` | Deterministic TorchScript policy exported after training finishes. |
| `params/env.yaml`, `params/agent.yaml`, `run.json` | Configuration, task/model identity, versions, seed, device and recovery metadata. |
| TensorBoard event files | Training and episode metrics from the task's local logger. |
| Evaluation JSON files | Reports written by the inference commands above. |

To use the registered random-turn task, replace the task ID in all commands with `Jsblab-Turn-C172P` and use the `c172p_turn` experiment directory. Keep the same task ID for training, inference and resume. Aircraft differences remain example data over shared components and the task registry. See the [full guide](docs/get-started.md) and [Milestone 2 acceptance workflow](requirements/23-generic-milestone.md#unified-milestone-2-acceptance) for baseline comparisons and complete validation.

Documentation traceability for these examples: SCP-006/011/013/016/021–023, RL-001/006/007/009, TST-232/233/359–363/367 and CHG-057–060/065. Runtime acceptance remains separate from usage examples.

## Package boundaries

| Package | Responsibility |
| --- | --- |
| [jsbsim_torch](packages/jsbsim_torch/README.md) | Standalone units/frames/tables, physical components, model construction, batched simulation and offline validation. |
| [jsblab](packages/jsblab/README.md) | Batched task environments, task managers, and rsl-rl adaptation around backend public contracts. |

Dependency direction is `jsblab → jsbsim_torch → PyTorch`; the training side additionally uses rsl-rl. The backend must not depend on tasks, rewards, a training framework, rendering, or one native JSBSim instance per environment. Reassess a separate backend repository only after stable interfaces and independent acceptance justify it.

Backend release version **1.3.3** identifies the fixed JSBSim v1.3.3 migration baseline. Version alignment does not establish full numerical or API compatibility. See [baseline provenance and upgrade policy](requirements/11-jsbsim-baseline.md).

## Environment and execution

Use one uv workspace, root `.venv` and `uv.lock`. Each member declares its own direct dependencies; jsblab references the workspace backend. Avoid system pip, Conda, manual import paths and separate member environments.

```sh
uv sync --locked --all-packages
```

Programs use `uv run --locked --package <member> <entry>`. Backend core dependency is Torch; training dependencies belong to jsblab. Installation compatibility ranges and recorded experiment versions have different purposes. See [environment conventions](docs/environment.md).

Verification that executes project logic belongs to the user unless explicitly authorized otherwise. Commands and resource estimates are documented in the [backend test guide](packages/jsbsim_torch/tests/README.md) and the [environment test guide](packages/jsblab/tests/README.md).

## Architecture and contracts

| Layer | Responsibility | Contract |
| --- | --- | --- |
| L0 | Units, frames, rotations, tables and numerical methods. | [Math and numerics](requirements/01-math-and-numerics.md) |
| L1 | Rigid bodies, environment, mass, aerodynamics, propulsion, controls and model descriptions. | [Flight dynamics](requirements/02-flight-dynamics-and-models.md) |
| L2 | Batched state, clocks, reset, randomness, faults and performance. | [Simulation](requirements/03-batched-simulation.md) |
| L3 | Actions, observations, commands, rewards, termination and randomization. | [Environments](requirements/04-environments-and-tasks.md) |
| L4 | rsl-rl adaptation, training, checkpoints and export. | [Training](requirements/05-rl-training.md) |
| L5 | Flight-control applications and aircraft/task expansion. | [Applications](requirements/06-uav-applications.md) |

The design reference is [mjlab](https://github.com/mujocolab/mjlab): adopt clear simulation ownership and composable training workflows, while using a flight-dynamics tensor backend. Upstream [JSBSim](https://github.com/JSBSim-Team/jsbsim) provides physics/configuration references and offline numerical data. [PyTorch](https://pytorch.org/) provides public tensor/linear-algebra APIs; [rsl-rl](https://github.com/leggedrobotics/rsl_rl) is the target training framework.

Detailed backend contracts cover [core local-frame physics](requirements/13-generic-backend.md), [offline native references](requirements/14-native-module-reference.md), [named component composition](requirements/15-generic-composition.md), [3D tables](requirements/16-three-dimensional-tables.md), and [generic runtime/model assembly](requirements/17-generic-runtime-and-models.md). An [abstract JSON example](docs/examples/generic-model.json) illustrates assembly without aircraft parameters.

Start with the [requirements index](requirements/README.md) and [architecture rationale](requirements/09-software-architecture.md). The [C172/JSBGym reference](requirements/12-first-aircraft-and-tasks.md) preserves future comparison semantics without fixing backend action/observation widths or update rates. Source placement is described in [docs](docs/README.md).

## Collaboration

Reuse mature functionality, keep dependencies minimal and use stable public interfaces. Link every change to requirement/test IDs and retain source, unit, coordinate and approximation boundaries. Document implementation separately from acceptance. All commit subjects/bodies use English. Develop on `develop` or a feature branch based on it, not directly on `main`; branch names do not use a `codex/` prefix. See [AGENTS.md](AGENTS.md).

Traceability for this documentation: SCP-006/008–020, BKE-001–026 declared subsets, TST-223 and CHG-022.
