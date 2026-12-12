# jsbsim_torch

Standalone PyTorch batched flight-dynamics backend for reusable aircraft models. Distribution name: `jsbsim-torch`; import name: `jsbsim_torch`. The backend depends on Torch, independently of task environments and training frameworks.

Release version 1.3.3 identifies the JSBSim v1.3.3 migration baseline, not complete compatibility. Source provenance and upgrade policy are defined in [the baseline contract](../../requirements/11-jsbsim-baseline.md).

The package separates units/frames/tables, physical components, model construction, runtime state and offline validation:

- `math`: SI conversion, FRD/NED quaternion operations and clamped tables.
- `dynamics`: rigid bodies, mass, atmosphere/wind, local flow, aerodynamic/propeller loads, shaft dynamics and control helpers.
- `models`: strict function XML, SI component assembly, signal validation and attributed initial-state ingestion.
- `sim`: common continuous/sampled state, RK4, integer-step scheduling, reset, faults, explicit random streams, parameters and checkpoints.
- `validation` and `tools`: offline native references, comparisons and performance tooling.

Core contracts: [backend feature list](../../requirements/10-jsbsim-torch.md), [local-frame physics](../../requirements/13-generic-backend.md), [composition](../../requirements/15-generic-composition.md), [3D tables](../../requirements/16-three-dimensional-tables.md), and [runtime/model assembly](../../requirements/17-generic-runtime-and-models.md). Coordinate/envelope and rotor-inertia limits are explicit in those contracts.

Use the shared uv workspace: `uv sync --locked --all-packages`; programs use `uv run --locked --package jsbsim-torch <entry>`. See [environment conventions](../../docs/environment.md). Test execution belongs to the user; commands for existing scripts are in [tests/README.md](tests/README.md).

Implementation and verification records belong in [implementation-status.md](../../requirements/implementation-status.md), [test.md](../../requirements/test.md) and [changes.md](../../requirements/changes.md). Traceability: SCP-014/015/020, BKE-001–026 and their declared subsets, TST-223/320–328; CHG-022 documentation review.
