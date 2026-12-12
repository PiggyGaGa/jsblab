# jsblab

PyTorch batched flight dynamics and reinforcement-learning environments for UAVs.

The project aims to bring JSBSim flight-dynamics capabilities into tensor-based CPU/GPU simulation and connect reusable flight tasks to rsl-rl. Its intended workflow spans physical model construction, parallel sampling, training, evaluation and policy export for multiple aircraft configurations.

Generic components come before aircraft-specific assets. Generality means reusable model and task interfaces, with explicit physical envelopes and acceptance criteria. It does not imply a single policy works on every UAV or that every JSBSim feature is compatible.

Implementation progress and verification evidence are maintained separately in [requirements/implementation-status.md](requirements/implementation-status.md), [the test index](requirements/test.md) and [the change log](requirements/changes.md).

## Package boundaries

| Package | Responsibility |
| --- | --- |
| [jsbsim_torch](packages/jsbsim_torch/README.md) | Standalone units/frames/tables, physical components, model construction, batched simulation and offline validation. |
| [jsblab](packages/jsblab/README.md) | Scene/entity interfaces, task composition and rsl-rl adaptation around backend public contracts. |

Dependency direction is `jsblab → jsbsim_torch → PyTorch`; the training side additionally uses rsl-rl. The backend must not depend on tasks, rewards, a training framework, rendering, or one native JSBSim instance per environment. Reassess a separate backend repository only after stable interfaces and independent acceptance justify it.

Backend release version **1.3.3** identifies the fixed JSBSim v1.3.3 migration baseline. Version alignment does not establish full numerical or API compatibility. See [baseline provenance and upgrade policy](requirements/11-jsbsim-baseline.md).

## Environment and execution

Use one uv workspace, root `.venv` and `uv.lock`. Each member declares its own direct dependencies; jsblab references the workspace backend. Avoid system pip, Conda, manual import paths and separate member environments.

```sh
uv sync --locked --all-packages
```

Programs use `uv run --locked --package <member> <entry>`. Backend core dependency is Torch; training dependencies belong to jsblab. Installation compatibility ranges and recorded experiment versions have different purposes. See [environment conventions](docs/environment.md).

Verification that executes project logic belongs to the user unless explicitly authorized otherwise. Existing commands and resource estimates are documented in [backend tests](packages/jsbsim_torch/tests/README.md). Planned cases without scripts must not be presented as executable commands.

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
