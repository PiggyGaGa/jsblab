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

## Related research

The following projects inform the development plan. Published experiment results
and repository feature lists are different kinds of evidence; neither establishes
jsblab's capabilities. GPU-parallel fixed-wing simulation already has published
precedents. Evaluate physics consistency, simulation performance and controller
quality separately.

| Project | Research question | Work and reported evidence | Relevance to jsblab |
| --- | --- | --- | --- |
| [NeuralPlane](https://github.com/xuecy22/NeuralPlane) | How can fixed-wing RL scale through GPU simulation? | Parallel dynamics, control/planning and multi-aircraft tasks; NeurIPS 2024 platform benchmarks. Million-aircraft single-step measurements are not million-aircraft end-to-end training results. | Parallelism benchmarks, task hierarchy and classical/RL control composition. |
| [AeroPlanax / Planax](https://github.com/xuecy22/AeroPlanax) | How can JAX support fixed-wing multi-agent and hierarchical learning? | Repository describes six-DOF dynamics, interpolation, PPO/MAPPO, formation, self-play and replay. A separate formal paper and its experimental conclusions were not confirmed in this review. | Functional state organization, lookup tables and multi-agent interfaces. |
| [FALCON-S](https://arxiv.org/html/2609.06046v1) | How do near-ground physics and model fidelity affect flight control? | A 2026 preprint studies ground effect, actuators, sensing and disturbances with Torch/Warp; compares LQR, MPPI, PPO, SAC and TD3, with cross-simulator experiments. | Physical-model boundaries, matched controller evaluation and reference validation. |
| [FW-JSBGym](https://github.com/Akkodis/FW-JSBGym) | When do model-free RL, model-based RL and PID work well? | Native JSBSim attitude experiments compare PID, PPO, SAC and TD-MPC under reference changes, turbulence and gusts, including action smoothness. | Immediate reference for control baselines and robustness evaluation. |
| [Gym-JSBSim](https://github.com/Gor-Ren/gym-jsbsim) | How can native JSBSim expose reusable RL control tasks? | Environment/property interfaces and altitude/heading/turn tasks for C172P, F15 and A320 configurations; not GPU-native dynamics. | Reference task semantics and offline native comparisons without adopting its Gym interface. |
| [TensorAeroSpace](https://github.com/TensorAeroSpace/TensorAeroSpace) | How can aerospace models and classical, adaptive and learning controllers share an evaluation toolkit? | A model/controller toolbox covering tracking and fault-tolerant control; its core six-DOF dynamics are described as NumPy-based. PyTorch agents do not imply GPU-native physics. | Controller baselines, parameter provenance and degradation scenarios. |
| [DiffAero](https://github.com/flyingbitac/diffaero) | How can differentiable physics improve quadrotor policy learning? | GPU physics/rendering, position/avoidance/racing tasks and differentiable/RL comparisons, including SHA2C and real-flight examples with PX4 inner control. | Gradient-based learning, dynamics abstraction and policy/flight-controller separation. |

See the [detailed research review and development roadmap](docs/research-roadmap.md)
for primary papers, experimental qualifications and concrete stage deliverables.

## Task families

Tasks are organized by objective using mjlab's family-level environment factory,
task-local `mdp/` and `config/<aircraft>/` pattern. Rate, attitude and basic
flight-state control share **`basic_control/`**. Aircraft and scenario differences
remain configuration; algorithms do not define task directories.

| Task directory | Objective | Suitable method types | mjlab reuse | jsblab capability snapshot |
| --- | --- | --- | --- | --- |
| [basic_control/](packages/jsblab/src/jsblab/tasks/basic_control/) | Rate, attitude, altitude, airspeed and heading/ground-track commands. | Mature PID/LQR and energy-control baselines; PPO or learned corrections for comparison. | Shared environment factory, managers, per-aircraft registration and rsl-rl lifecycle. | Partial: current C172P altitude/ground-track variants live here. Rate, attitude and airspeed objectives are not yet independent tasks. Historical heading-policy evidence is against zero actions; post-relocation regression is Pending user execution. |
| [tracking/](packages/jsblab/src/jsblab/tasks/tracking/) | Follow a supplied position, geometric path or time-referenced trajectory. | Position/trajectory control, guidance and MPC; hierarchical RL where appropriate. | Reuse command/reward/observation mechanisms with flight-specific reference semantics. | Scaffold only; no registered tasks. Hover/position, path following and timed trajectory tracking must have distinct contracts. |
| [takeoff_landing/](packages/jsblab/src/jsblab/tasks/takeoff_landing/) | Takeoff, approach, flare and touchdown phases. | Mature phase logic plus classical control/MPC; compare RL or hybrid control after physical validation. | Reuse managers and task configuration; flight-phase and ground models need adaptation. | Scaffold only; generic backend contact exists, but no complete takeoff/landing task. |
| [navigation/](packages/jsblab/src/jsblab/tasks/navigation/) | Choose destinations/routes for missions, search and obstacle-aware flight. | Mature planning with low-level control; hierarchical RL for complex decisions. | Command/observation lifecycle is reusable; MuJoCo camera/raycast code remains a port reference. | Scaffold only; no registered navigation or native perception task. |
| [multi_agent/](packages/jsblab/src/jsblab/tasks/multi_agent/) | Coordinate or compete with interacting aircraft. | Formation/distributed control or planning; multi-agent RL for interaction studies. | Reuse common task mechanisms; shared-world and agent contracts need separate work. | Scaffold only; independent parallel environments are not interacting agents. |

`tracking` follows a given reference; `navigation` decides where/how to go.
Wind, uncertainty and degradation are scenario configurations over these
families. Physical models stay in the backend/assets rather than task folders.
Existing `Jsblab-Heading-C172P` and `Jsblab-Turn-C172P` IDs and CLI commands
are retained. See the [task layout](packages/jsblab/src/jsblab/tasks/README.md)
and [organization/verification contract](requirements/28-task-organization.md).

## Development roadmap

Advance through reusable capabilities rather than aircraft-specific code paths.
Reuse mjlab's applicable interfaces and lifecycle, keep rsl-rl as the training
integration target, and add only the flight-specific components each stage needs.
The stages below are workstreams, not another directory hierarchy. Dynamics
validation, performance and robustness cut across the task families above.
The status columns are a requested snapshot as of **2026-12-14**; the
[implementation ledger](requirements/implementation-status.md#roadmap-capability-snapshot-chg-080)
maintains the detailed implementation and evidence boundaries. mjlab supplies
reusable framework functionality; its MuJoCo-backed features do not establish
native flight capabilities.

| Order | Theme and intended outcome | Suitable method types | Main references | mjlab reuse status | jsblab capability snapshot |
| --- | --- | --- | --- | --- | --- |
| 1 | Basic flight control in `basic_control/`: shared stabilization/state-command tasks and fair baselines. | Prefer mature PID/LQR for nominal control; TECS for energy tasks. Compare PPO or a classical controller plus learned correction under matched conditions. | FW-JSBGym, Gym-JSBSim | Registry, managers, rsl-rl adapter and train/play/checkpoint lifecycle are available and ported; aircraft controllers need separate integration. | Partial: C172P altitude/ground-track variants have been relocated with preserved contracts; new-source regression is Pending user execution. Historical heading training/inference/continuation evidence is against zero actions. Turn quality and tuned classical baselines remain outstanding. |
| 2 | Dynamics credibility and efficiency: declared envelopes, native comparisons and separate physics/training measurements. | Numerical reference comparisons and controlled benchmarks; this is validation infrastructure, not a choice of flight controller. | NeuralPlane, FALCON-S | Batched execution and runner/logging structure are reusable; MuJoCo/Warp physics cannot replace JSBSim reference validation. | Partial: recorded generic CPU/CUDA and selected native comparisons Passed; short C172P open-loop comparison exists. Broader equivalence and the unified performance study remain outstanding. |
| 3 | Robustness/adaptation through scenario configuration: wind, uncertain parameters, mass/CG changes and actuator degradation. | Robust/adaptive control and MPC as baselines; compare randomized RL or learned corrections where uncertainty/coupling warrants them. | FW-JSBGym, TensorAeroSpace | Event/curriculum managers and observation noise/history/delay tools are available and ported; flight disturbances and fault semantics require backend-specific terms. | Partial: wind, fuel/variable mass and actuator components exist. Dedicated robust/fault-tolerant tasks and held-out controller comparisons are not established. |
| 4 | Configurations/complex flight: model data and per-aircraft profiles; `tracking/` and `takeoff_landing/` for spatial references and flight phases. | Prefer classical control for initial hover/cruise and routine flight phases; compare nonlinear MPC, RL or hybrid control for strong coupling after model validation. | FALCON-S, DiffAero | Configuration, registry and shared managers are reusable; robot/MuJoCo plant models do not provide aircraft aerodynamics or propulsion. | Partial foundation: piston/propeller assembly and generic contact exist. Tracking/takeoff_landing packages are scaffolds, not accepted tasks; other airframe capabilities remain outstanding. |
| 5 | Decisions/perception/multiple aircraft in `navigation/` and `multi_agent/`, over reused low-level control. | Prefer mature planning plus low-level control for known tasks; study hierarchical RL or multi-agent RL for complex decisions and interactions. | NeuralPlane, Planax, DiffAero | Command/observation lifecycle is reusable. Camera/raycast implementations are MuJoCo/Warp-bound port references, not native flight sensors. | Scaffold packages only: native perception, interaction geometry and multi-aircraft contracts need development. Independent parallel rows are not interacting agents. |

Start with stages 1 and 2 before drawing conclusions about robust or advanced
control. Later stages can branch once their physical prerequisites are validated;
a complete set of fixed-wing maneuvers is not a prerequisite for every multirotor
extension. Detailed work packages and numerical gates belong in requirements;
the roadmap does not claim that RL outperforms a tuned classical controller.

Research/roadmap traceability: SCP-002/005–008/010–014/022/023,
ENV-015–017, APP-001–009, VAL-001–009, TST-390/391/393/394 and CHG-079/080/082.
