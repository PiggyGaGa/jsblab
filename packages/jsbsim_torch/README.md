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

## Physics profiling

Attach a fresh profiler to an existing simulation on its stepping thread.
The following snippet holds the usual batched controls constant for 15 steps.
The profiler is optional and excluded from snapshots.

```python
from jsbsim_torch import PhysicsProfiler

profile = PhysicsProfiler(steps=10, warmup_steps=5)
sim.profiler = profile
try:
    while profile.active:
        sim.step(controls)
finally:
    sim.profiler = None
report = profile.summary()
for phase in report["phases"]:
    print(phase["name"], phase["self_ms_per_step"], phase["calls_per_step"])
```

Call `profile.stop()` between steps to keep a partial report. In a component
callback, use `with physics_region("Actuator response"):` after importing
`physics_region` from `jsbsim_torch`. Use a stable name per operation.
Nested calls subtract their time from the parent. The CPU clock measures host
time. CUDA events measure the current stream and wait once per recorded step.
Sampling can affect throughput. Compare uninstrumented runs separately.

For operator-level attribution, enable `record_functions=True` on a short
capture inside an existing `torch.profiler.profile()` session. Its trace
includes `physics::` regions. See [PRF-001/002](../../requirements/31-physics-profiling.md)
for timing semantics, numerical constraints and user-run checks.

## Regional compilation

Use a representative control batch with an existing simulation. The fixed
model topology, batch shape, device and dtype should match the intended run.

```python
details = sim.compile_physics(controls)
print(details["warmup_seconds"], details["regions"])
result = sim.step(controls)
sim.use_eager_physics()
```

Compilation and warmup run on a separate physics tick with private state,
faults and clocks. The topology and parameters are shared read-only, so the
usual pure callback contract applies. The profiler excludes the warmup.
The simulation switches dispatch only after successful warmup. Compiler
errors propagate to the caller. Compiled code is excluded from snapshots.
Use the same mode for replay and validate numerical agreement across modes
on each workload. See [PRF-005](../../requirements/31-physics-profiling.md#compiled-physics).

On a CUDA simulation, `sim.compile_physics(controls, cuda_graph=True)`
warms and captures a full control step using private fixed-address buffers.
The simulation refreshes commands, state, clocks and base mass parameters
before replay. Graph mode requires static model topology, tensor metadata
and capture-compatible callbacks. Recompile after replacing model-side
parameter tensors. Use `sim.use_eager_physics()` to release the graph.
See the [fused physics and CUDA graph contract](../../requirements/31-physics-profiling.md#fused-model-evaluation-and-cuda-graph-execution)
for the measured comparisons and verification procedures.

For automatic startup selection, call `sim.configure_physics(controls)`.
It prefers CUDA graph replay on CUDA and regional compilation on CPU.
The returned report contains the requested and effective modes,
startup time and fallback reasons. Pass `mode="eager"`, `mode="compiled"`
or `mode="cuda-graph"` to require an explicit mode. Bare standalone
Simulation construction uses eager until the caller configures execution
with representative control inputs. Train and play configure auto by
default. See [the automatic selection contract](../../requirements/31-physics-profiling.md#automatic-physics-mode-selection).
