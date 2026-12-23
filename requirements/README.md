# Requirements

This directory defines the PyTorch flight-dynamics backend, batched UAV environments, and rsl-rl integration. Requirements, implementation, and acceptance are distinct. Keep progress in [implementation-status.md](implementation-status.md), evidence in test-results, and changes in [changes.md](changes.md).

## Reading order

The [native flight viewer contract](27-flight-viewer.md) defines the optional
Viser adaptation and user-run acceptance (VIS-001–004, TST-372–375, CHG-072).

| Document | Purpose |
| --- | --- |
| [00-scope.md](00-scope.md) | Goals, product boundaries and collaboration constraints. |
| [01-math-and-numerics.md](01-math-and-numerics.md) | L0: units, frames, rotations and numerical methods. |
| [02-flight-dynamics-and-models.md](02-flight-dynamics-and-models.md) | L1: dynamics and model compatibility requirements. |
| [03-batched-simulation.md](03-batched-simulation.md) | L2: state, runtime, reset, randomness and performance. |
| [04-environments-and-tasks.md](04-environments-and-tasks.md) | L3: environment/task/data contracts. |
| [05-rl-training.md](05-rl-training.md) | L4: rsl-rl adaptation and training workflows. |
| [06-uav-applications.md](06-uav-applications.md) | L5: applications and aircraft expansion. |
| [07-validation-and-milestones.md](07-validation-and-milestones.md) | Cross-layer acceptance and milestone criteria. |
| [08-open-decisions.md](08-open-decisions.md) | Open choices and recorded decisions. |
| [09-software-architecture.md](09-software-architecture.md) | Architecture, ownership and mjlab reference rationale. |
| [10-jsbsim-torch.md](10-jsbsim-torch.md) | Backend feature list, boundaries and priorities. |
| [11-jsbsim-baseline.md](11-jsbsim-baseline.md) | Fixed upstream migration baseline and version policy. |
| [12-first-aircraft-and-tasks.md](12-first-aircraft-and-tasks.md) | Deferred C172/JSBGym reference case and source semantics. |
| [13-generic-backend.md](13-generic-backend.md) | Core local-frame backend contract and limitations. |
| [14-native-module-reference.md](14-native-module-reference.md) | Explicit atmosphere profile and offline native comparison. |
| [15-generic-composition.md](15-generic-composition.md) | Named state, components, actuator bank and loads. |
| [16-three-dimensional-tables.md](16-three-dimensional-tables.md) | Independent-slice 3D tables and strict XML subset. |
| [17-generic-runtime-and-models.md](17-generic-runtime-and-models.md) | Random/wind/flow, shafts, sampled systems, assembly, parameters and initialization. |
| [18-generic-verification.md](18-generic-verification.md) | User-run module verification, independent expectations, tolerances, resources and reporting artifacts. |
| [19-generic-ground-contact.md](19-generic-ground-contact.md) | Translating planes, compliant point/skid loads, friction, strict assembly and contact verification. |
| [20-cuda-native-verification.md](20-cuda-native-verification.md) | User-run CUDA regression and native CPU/CUDA precision matrix, prerequisites, acceptance and artifacts. |
| [21-fuel-and-variable-mass.md](21-fuel-and-variable-mass.md) | Reservoir bounds, co-moving fuel loss, stage mass/CG/inertia, kinematics, assembly and user-run verification. |
| [22-jsblab-environment.md](22-jsblab-environment.md) | mjlab port provenance, native batch environment, VecEnv adapter, and CPU acceptance. |
| [23-generic-milestone.md](23-generic-milestone.md) | Two milestone exit criteria, generic action and reset contracts, and CPU acceptance. |
| [24-mjlab-reuse-audit.md](24-mjlab-reuse-audit.md) | Static functionality reuse audit, justified flight adaptations and planned remediation; SCP-008/012/023, TST-233, CHG-059. |
| [25-copied-mjlab-flight-adaptation.md](25-copied-mjlab-flight-adaptation.md) | Adapt the user-copied mjlab source to jsbsim_torch; source inventory, retained functionality, backend differences and user-run acceptance; TST-233/359–363, CHG-060. |
| [26-upstream-content-cleanup.md](26-upstream-content-cleanup.md) | Remove unrelated robot/MuJoCo simulation content; preserve native flight physics and the user's selected sensor/viewer port references; source inventory and validation boundaries; TST-330–332/364–369, CHG-062–066. |
| [28-task-organization.md](28-task-organization.md) | Objective-based task families, merged basic_control, mjlab per-aircraft configuration pattern and preserved task contracts; ENV-015–017, TST-393/394, CHG-082. |
| [29-level-trim.md](29-level-trim.md) | Batched level trim, aircraft configuration, reset and reporting. TRM-001–003, TST-402/403, CHG-090. |
| [30-cruise-control.md](30-cruise-control.md) | Trimmed cruise, generic tracking statistics and post-training evaluation. ENV-021–023, TST-424–427, CHG-107. |
| [31-physics-profiling.md](31-physics-profiling.md) | Batched profiling, Viser capture, fused regional compilation, CUDA graph and automatic mode selection. PRF-001–008, VIS-029–032, TST-428–444, CHG-108–112. |
| [32-hierarchical-flight-control.md](32-hierarchical-flight-control.md) | Milestone 3 priorities, shared controller policy and evaluation, basic control, hierarchical tracking and later tasks. CTL-001–007, TST-446–453, CHG-114. |
| [implementation-status.md](implementation-status.md) | Separate implementation/verification ledger. |
| [test.md](test.md) | Requirement–test links, plans and evidence status. |
| [changes.md](changes.md) | Traceable change records. |
| [../docs/README.md](../docs/README.md) | Repository placement and ownership rules. |
| [../docs/environment.md](../docs/environment.md) | uv workspace, dependencies and execution conventions. |

## Conventions and workflow

Stable IDs use SCP/NUM/FDM/SIM/ENV/RL/APP/VAL, with BKE for backend, ARC for architecture and TST for acceptance. P0 is essential to a credible initial training workflow, P1 is prioritized expansion and P2 is later capability. Unfrozen numerical thresholds remain TBD. Compatibility claims require an explicit version, supported subset, envelope and error criterion.

Follow the user's generic-first scope: independent jsbsim_torch and jsblab packages, native batched Torch state, thin public rsl-rl adaptation, and no aircraft-specific constants in backend interfaces. C172/JSBGym remains a future reference case rather than a fixed action/observation layout.

Reuse mature functionality and keep dependency requirements separate from recorded experiment versions. uv owns both workspace members and the shared lock/environment. Runtime uses public interfaces and declared coordinate/unit conventions.

Every change links requirement/test IDs and updates the change log/test index. Manual review covers documentation-only changes. Verification that executes project logic is performed by the user unless explicitly authorized otherwise. Explicitly deferred script work remains Planned until scripts are supplied; delivery alone is Pending user execution, not Passed. Rules in [AGENTS.md](../AGENTS.md) govern collaboration and English documentation.
