# Batched physics profiling and optimization

CHG-108/109 · 2026-12-21 · SCP-022/023 · NUM-002/003/004/010 · PRF-001–004 · VIS-029 · TST-428–435

## Scope

- PRF-001. Offer an optional finite profiler on each standalone
  `Simulation`. A sample covers one complete batch advance, including all
  substeps, excluding policy and viewer work. Count completed warmup steps
  separately. Discard interrupted steps. Stop automatically at the requested
  sample count. Keep reports outside snapshots, reset state and model IDs.
- VIS-029. Use the same profiler in headless play and Viser. Start and stop
  recording through the viewer action queue. Show the costliest phases
  first, with exclusive time, percentage and calls per batch step. Preserve
  a final report for session export. Leave timing disabled by default.
- PRF-002. Optimize measured operations without changing input units,
  fault handling, step size, RK4 stages, actuator timing or task contracts.
  Keep batched operation for all supported aircraft. A model ID, task
  name or hardware-specific branch must never select a physics shortcut.
- PRF-003. Share pure transforms of sanitized, held commands for one control
  step. Keep all state-dependent work on its original schedule. Reuse
  parallel-axis terms inside a single mass sample and batch independent
  curve queries and finite checks. Preserve row-local fault isolation.
- PRF-004. Share the normalized body-to-NED matrix for exactly one read-only
  RK stage and charge its cost once. Mutable state reads must always reflect
  changes, including in-place edits, reset and snapshot restoration.

## Reuse and timing semantics

Use the copied mjlab `viewer/base.py` main loop, queued actions and
`viewer/viser/viewer.py` GUI lifecycle from `thirdparty/mjlab/src/mjlab/`.
The adjacent `../mjlab/src/mjlab/viewer/viser/viewer.py` timing controls and
`timing.py::ViserTimingSession` supply the finite warmup, collection,
completion and percentile workflow. The adjacent timing extension is absent
from the vendored copy. Count complete steps for reproducible headless and
paused runs. The original rendering wall-clock phases cannot describe
nested RK4 callbacks, so the backend owns the following measurements.

- Use a context-local stack of labeled intervals. Reentering a child stops
  charging the parent until return. The residual interval is Step overhead.
  Report arithmetic mean, median and nearest-rank p95 of full step times.
  Phase shares use summed elapsed times over the whole window. A packed
  operation counts as one dispatch, independent of its table and batch sizes.
- Use standard-library host clocks on CPU and PyTorch events on the current
  CUDA stream. Wait on the last event once per recorded CUDA step. This
  opt-in exception to VIS-028 permits stream timing without synchronizing at
  each phase. Events can include idle gaps and miss independent side streams.
  Probe overhead and the outer host timer have different scopes. Compare
  Actual RT again without probes before claiming a real-time improvement.
- Use the public `torch.profiler.record_function` interface on request for
  deeper operator analysis. No extra profiler dependency or viewer import
  is required. Component names and custom regions are supplied by the model.
  [Standalone API](../packages/jsbsim_torch/README.md#physics-profiling)
  and [viewer workflow](../docs/flight-viewer.md#physics-breakdown).

## Measured changes

1. XML input validation runs once per external property per evaluation.
   Reuse positive property values internally and keep direct outputs
   independent. Group independent 1D and 2D tables by dimension at load time.
   Use PyTorch `pad_sequence`, `searchsorted`, `gather` and `lerp` on the
   original knots. Only axes use padding. Skip packing when the estimated
   padded axis count exceeds eight times the original element count.
   Keep dependent, 3D and ungrouped lookups on their existing paths.
   Preserve signed queries, singleton axes, clamping, row-first interpolation,
   nonfinite diagnostics and interior gradients. Recompute all queries at
   each stage.
2. Within each flight sample, reuse one normalized body-to-NED matrix for
   air-relative velocity, ground velocity, CG motion, airframe reference
   height and propeller point flow. Continue sampling wind at each point.
   Initially the rigid-body derivative shared a second matrix for gravity
   and position. The fourth change below combines the two computations.
3. Use the current mass sample's arms and parallel-axis tensors in both
   gross inertia and its derivative. Keep all 84 mass samples per control
   step in the measured model. Combine finite checks across small fields
   within each row. Apply the existing packed lookup to advance-ratio and
   optional Mach curves with their original grids. The sampled angle of
   attack reads local flow without evaluating pressure or density.
   `StageContext.map_controls` uses a step-local context keyed by transform
   and layout for the same held input tensor. Only stateless command maps
   qualify. Direct evaluations, including trim, use fresh inputs. The scope
   ends on return or exception. No history or checkpoint fields are added.
4. Group the symmetric quaternion products in `math/rotation.py`. The
   read-only `_StageState` uses standard-library `cached_property` to provide
   one matrix to environment, loads and rigid-body dynamics. Each stage
   receives a new object after the existing invalid-row quarantine.
   Ordinary `FlightState` objects recompute the property on every access.

## MuJoCo Warp comparison

The references below describe the installation used by adjacent mjlab.
It uses mujoco-warp 3.16.0 at `8ffab7a5810bf82ef6156025b6765e5122532cde`
and warp-lang 1.18.0. The separate `../mujoco_warp` checkout at `b4f0688`
differs. Paths inside the installed package are relative to
`../mjlab/.venv/lib/python3.13/site-packages/mujoco_warp/_src/`.

- `smooth.py::_compute_body_matrices` writes a rotation matrix per world
  and body. `com_pos` consumes the shared data. `math.py::quat_to_mat`
  computes common products inside a Warp function. The PyTorch version
  retains the existing normalized diagonal formula and operation order.
- `forward.py::step` calls `forward` once. RK4 accumulates that first
  result and calls `forward` on three perturbed states. Position,
  velocity and actuation are evaluated for each state. This motivates
  the short lifetime of derived matrices. It does not justify freezing
  state-dependent actuators, fuel masses or forces for a whole step.
- `../mjlab/src/mjlab/envs/manager_based_rl_env.py` processes an action once
  and applies it per substep. The JSBSim adaptation shares only pure
  feedforward mappings of held inputs. `warp_util.py::event_scope` records
  nested GPU events. jsbsim_torch reports exclusive times and also supports
  CPU wall clocks.
- `../mjlab/src/mjlab/sim/sim.py::create_graph` captures Warp calls on eligible
  CUDA devices. Its `step` replays the graph or calls the backend directly.
  These CPU measurements use PyTorch without graph capture. No new Warp
  dependency, solver change or GPU speed claim follows from this comparison.

## User verification

- TST-428/429/431/433. Run `bash tests/integration/verify_flight_viewer.sh`.
  Allow 1–5 minutes and up to 4 GiB RAM with cached packages. CPU logs,
  source manifests and installed versions go to `outputs/flight-viewer/cpu.*/`.
  Check exclusive accounting, failed steps, exact replay with profiling,
  headless JSON, Viser actions, mixed grids, gradients, nonfinite cases and
  changed attitudes. Check control-step isolation, moving CG, independent
  Mach tables and angle-only reads. The full backend count guards in the
  milestone and aircraft wrappers track 256 test methods including the
  profiling and performance cases. For interactive review, follow the viewer workflow,
  pause and resume during warmup, stop early, repeat to completion, and
  check that an environment selection leaves the batch size unchanged.
- TST-430/432/434/435. Compare the same trained policy, model, CPU, seed, batch and
  launch arguments across changes. Allow 15–60 seconds and 1–3 GiB RAM per
  short capture. Use a new output filename to retain earlier evidence.

```bash
mkdir -p outputs/physics-profile
uv run --locked --offline --no-sync --no-cache --package jsblab \
  play Jsblab-Heading-C172P --agent trained \
  --checkpoint-file logs/rsl_rl/c172p_track/2026-12-13_17-45-04_milestone2/model_299.pt \
  --device cpu --num-envs 4 --seed 100 --steps 15 \
  --physics-profile-steps 10 --physics-warmup-steps 5 \
  --output outputs/physics-profile/heading-cpu-repeat.json
```

Check completion, model identity, sample count, phase shares, reward, task
metrics and faults. A faster sample supports prioritization only. Long-run
throughput, CUDA, physical regression and closed-loop performance require
separate evidence. See the [experiment record](#cpu-experiment).

## CPU experiment

User-run on 2026-12-21 in the working tree based on `878715a`.
Local environment metadata records CPython 3.10.12, Torch 2.14.1+cu130 and
jsbsim-torch 1.3.3. The model, checkpoint and arguments are given above.
Float32 CPU, four environments, 1/60 s physics, decimation 12, 48 RK4
stage evaluations per control step. Each row records ten samples after
five warmup steps. The source reports are in `outputs/physics-profile/`.

| Report | Mean ms | Median ms | p95 ms | Table ms (calls) | XML self ms | Air data self ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `heading-cpu.json` | 396.32 | 396.91 | 408.81 | 70.87 (864) | 55.89 | 47.18 |
| `heading-cpu-after.json` | 327.32 | 324.23 | 351.09 | 27.77 (336) | 21.89 | 49.49 |
| `heading-cpu-rotation.json` | 251.26 | 250.62 | 260.02 | 25.31 (336) | 20.05 | 23.60 |
| `heading-cpu-batch.json` | 210.63 | 210.60 | 211.49 | 15.30 (192) | 20.06 | 23.05 |
| `heading-cpu-stage.json` | 198.61 | 198.17 | 202.32 | 15.20 (192) | 19.51 | 15.56 |

The successive changes reduced mean step time by 17.4%, 23.2%, 16.2%
and 5.7%. All five reports have identical task metrics, mean reward
0.9561963200569152 and zero faulted transitions or observation faults.
These aggregates cannot establish state-by-state numerical equivalence.

After the second change, fuel mass led at 31.07 ms. The third reduced this
to 23.96 ms and reduced flight control evaluation from 48 calls (14.33 ms)
to one (0.31 ms). The fourth records 48 Stage rotation calls (5.74 ms).
Compare air data plus rigid body dynamics plus the new rotation row
as a group, since the attribution boundary moved. Together these went from
38.73 to 29.68 ms. Fuel mass remains the largest phase at 23.59 ms.

The final mean leaves 1.39 ms of the 200 ms budget and p95 exceeds it.
Measure sustained Actual RT in Viser with recording off before drawing
conclusions about end-to-end playback.

## Compiled physics

CHG-110 · PRF-005 · VIS-030 · TST-436–438 · 2026-12-22

The user reported **218.21 ms** for Physics in Viser at 0.87×, with a
200 ms budget, 0.88 ms viewer sync, 0.28 ms policy and observations,
2.82 ms environment overhead and 1.41 ms checks and scene. The target
is 150–170 ms per batch or faster. Reaching 170 ms requires about 22.1%
less physics time. The earlier 198.61 ms measurement was a different
headless, instrumented run. Keep those baselines separate.

### Execution contract

- PRF-005. Expose optional TorchInductor compilation on any Simulation
  without a task, aircraft, XML path or dependency on jsblab. Eager execution
  remains the default. Reuse the existing implementation of each operation
  in both modes, including device, dtype, finite checks and physical units.
  Preserve substep decimation, RK4, sampling, row rollback, and reset.
- VIS-030. Accept `--physics-mode eager` or `--physics-mode compiled` in
  play. Before launching Viser or starting a headless rollout, warm up
  one physics substep with representative batched commands, cloned flight
  state, ticks and faults. Keep the same read-only model parameters, pure
  callbacks and control shape. Never advance policy, RNG, recorder or viewer
  counters during warmup. The scratch step cannot populate the live profile.
  Report warmup wall time separately. Changing tensor metadata or model
  configuration can still require later compilation.
- The opt-in regions cover the stage quaternion transform, standard
  atmosphere, tank mass and rates, piston demand, delivered power, shaft
  with propeller loads, standalone propeller loads, and grouped tables.
  Each model only uses the regions reached by its own computations.
  The simulation controls dispatch through a context-local compiler.
  During tracing, nested operations use the same function body directly.
  For example, a compiled shaft region can include Mach interpolation,
  aerodynamic loads and gyroscopic terms. Compare aggregate cost across
  modes because child timing moves to the parent. The fuel label now
  starts at the tank computation after the state slices have been obtained.
- The compiler uses public `torch.compile` with `backend="inductor"`,
  `fullgraph=True`, `dynamic=False` for fixed batch shapes. Unsupported
  traces should fail visibly. The new dispatch is installed only after a
  successful warmup. Snapshots omit compiler objects and performance data.
  A compiled region can produce several kernels. Region count alone
  cannot establish fusion. Compiler optimization can change floating-point
  rounding, so cross-mode comparisons use tolerances and exact fault flags.

### Reuse and research references

The adjacent mjlab `src/mjlab/sim/sim.py` prepares repeated execution
before playback. Installed MuJoCo Warp 3.16.0
`_src/forward.py::_rk_accumulate_velocity_acceleration` uses a Warp kernel
for related batched tensor work while `rungekutta4` orchestrates evaluations.
The backend uses these boundaries as a design reference. It keeps the
outer control loop, Python callbacks, fault transaction and instrumentation
outside compilation. Capturing a full control step would specialize repeated
substeps, arbitrary Python models and instrumentation together. The
regional approach keeps the existing Torch dependency and works on CPU.
It does not activate CUDA Graph replay or import Warp.

See PyTorch's [regional compilation recipe](https://docs.pytorch.org/tutorials/recipes/regional_compilation.html),
[compile API](https://docs.pytorch.org/docs/stable/generated/torch.compile)
and [full-graph behavior](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/programming_model.fullgraph_true.html).
The workspace contains Torch 2.14.1+cu130 and CPython 3.10.12.
Use the runtime report to identify the actual build used for each capture.

### Compiler verification

All commands below are user-run. From the repository root, allow 1–5 minutes
for a cold CPU compiler start per new configuration, 2–6 GiB RAM and
additional disk space for the compiler cache. A Linux C++ compiler and
the locked workspace are required. Cached runs can be shorter.

**TST-436.** Compare three control steps in eager and compiled mode,
including a row with invalid input and indexed reset. Require exact
faults, ticks, same-mode replay and unchanged warmup snapshots. Compare
float32 flight and subsystem states with atol 1e-5 and rtol 1e-4 for this
short regression. Also check a float64 synthetic component, forced warmup
failure, profile exclusion and return to eager execution.

```bash
set -o pipefail
mkdir -p outputs/physics-profile
TORCHINDUCTOR_COMPILE_THREADS=2 uv run --locked --no-sync --package jsblab \
  tests/integration/verify_compiled_physics.py 2>&1 | tee outputs/physics-profile/compiler-check.log
```

**TST-437.** Use the same 4-environment trained run as the CPU experiment.
Check completion, warmup duration, compiled names, region costs, fault
counts, reward and tracking metrics. A short profile diagnoses the CPU path.
For optional generated-code inspection, prefix the same command with
`TORCH_LOGS=output_code,recompiles` and retain stderr separately. Review
the generated loops and remaining external calls. Avoid verbose compiler
logging when measuring throughput.

```bash
set -o pipefail
mkdir -p outputs/physics-profile
TORCHINDUCTOR_COMPILE_THREADS=2 \
uv run --locked --offline --no-sync --no-cache --package jsblab \
  play Jsblab-Heading-C172P --agent trained \
  --checkpoint-file logs/rsl_rl/c172p_track/2026-12-13_17-45-04_milestone2/model_299.pt \
  --device cpu --num-envs 4 --seed 100 --steps 15 \
  --physics-mode compiled --physics-profile-steps 10 \
  --output outputs/physics-profile/heading-cpu-compiled.json \
  2>&1 | tee outputs/physics-profile/heading-cpu-compiled.log
```

**TST-438.** Run matched Viser sessions with the profiler off. Open the
viewer, press Play at 1× and avoid pauses or resets in each run. Allow
about 30–60 seconds per session after startup. Compare Physics in
`host_ms_per_step`, check the 170 ms upper target and record sustained
Actual RT separately from the physics result. Record compilation time
and any errors. Repeat noisy runs under comparable host load.

```bash
mkdir -p outputs/physics-profile
for mode in eager compiled; do
  TORCHINDUCTOR_COMPILE_THREADS=2 \
  uv run --locked --package jsblab --extra viewer \
    play Jsblab-Heading-C172P --agent trained \
    --checkpoint-file logs/rsl_rl/c172p_track/2026-12-13_17-45-04_milestone2/model_299.pt \
    --viewer viser --device cpu --num-envs 4 --max-extra-envs 3 \
    --seed 100 --steps 150 --physics-mode "$mode" \
    --output "outputs/physics-profile/heading-viser-$mode.json" || break
done
```

### Compiled CPU results

The user ran TST-437 on the same trained policy, seed and four-environment
batch as the stage profile. The PyTorch 2.14.1+cu130 report lists seven
compiled region names. Warmup took 27.20 s, excluded from the following
ten measured control steps after five additional warmup steps.

| Report in `outputs/physics-profile/` | Mean ms | Median ms | p95 ms | Faulted transitions | Observation faults |
| --- | ---: | ---: | ---: | ---: | ---: |
| `heading-cpu-stage.json` | 198.61 | 198.17 | 202.32 | 0 | 0 |
| `heading-cpu-compiled.json` | 147.51 | 147.34 | 149.03 | 0 | 0 |

The compiled sample saved 51.11 ms per step (25.7%). Mean reward
0.9561963200569152 and reported altitude and ground track metrics agreed.
The maximum absolute change in reported action-delta RMS was under 2e-8.
This is a short closed-loop smoke comparison. It does not establish
state parity, long-term stability or Viser wall time.

| Grouped self times per step | Eager ms | Compiled ms |
| --- | ---: | ---: |
| Shaft, propeller, engine output and table lookup | 42.80 | 17.49 |
| Fuel mass and mass-properties wrapper | 27.08 | 13.35 |
| Engine demand | 15.21 | 4.85 |
| Atmosphere | 9.79 | 4.87 |
| Stage rotation | 5.74 | 3.99 |

Read-only inspection of the eight TorchInductor Python wrappers generated
during the run in `/tmp/torchinductor_liana/` found 11 C++ fused entry
definitions and six external ATen searchsorted call sites. For example,
the wrapper with prefix `c32tfq6l4fa` combines reductions, arithmetic and
masking. The wrapper with prefix `cbjqqmzftlo` has separate fused operations
around a searchsorted call. These are cache artifacts specific to this
build. The counts are static definitions and call sites, independent of
the number of times they run. Diagnostics need no imports from that cache.
The largest remaining exclusive row is XML expressions at 20.13 ms.

## Fused model evaluation and CUDA graph execution

CHG-111 · PRF-006/007 · VIS-031 · TST-439–442 · 2026-12-22

The repeat CPU capture in `outputs/physics-profile/heading-cpu-compiled.json`
recorded 144.79 ms mean and 149.28 ms p95 with four environments. The
XML expression, aerodynamic and standalone table regions together
accounted for 41.81 ms. Air data, atmosphere and stage rotation accounted
for 25.63 ms. The training log for
`c172p_cruise/2026-12-21_21-12-49_control` recorded approximately 927 ms
per batch collection step with 2,048 environments. The latter includes
policy and environment work. The CPU target is a 100–120 ms mean or faster
with the same model, policy, seed and batch as the CPU capture.

### Execution requirements

- PRF-006. Reuse the existing XML parser, topological dependency ordering,
  expression operators and interpolators to compile an uninterrupted
  aerodynamic region. Assign deterministic integer lookup keys while
  parsing. Preserve missing-property checks, table dimensions and
  per-slice boundaries, unit conversions, force reference points and
  nonfinite outputs. The input surface mapping stays step-local.
- Fuse the air-data calculation and atmosphere after resolving wind
  callbacks and the current stage rotation. Compute multiple rotor
  point winds and point flow over environment and rotor dimensions.
  WindField supports vectorized heights, and arbitrary compatible wind
  callbacks retain their per-location evaluation interface. Fuse demand,
  delivered power, point flow and shaft loads. Keep the once-per-substep
  fuel-demand schedule and all per-stage force evaluations.
- Compile model-load validation with the rigid-body rates and the existing
  dense inertia solve. Compile mass fallback masks separately. Preserve
  row-local fault codes, projection, solver and integration schedule.
  When compiled, nested table and engine work is charged to the enclosing
  graph. Compare combined region costs across versions.
- PRF-007. Offer opt-in compilation in both train and play, including
  per-rank warmup before PPO collection. Expose mode, regional
  compilation evidence and warmup duration in run metadata. Preserve
  eager defaults, checkpoint identity and the existing rollout contract.
- VIS-031. Expose `cuda-graph` as an experimental CUDA-only mode. Capture
  one complete control step on a side stream after warmup using private,
  fixed-address state, fault, clock, gravity, mass and command tensors.
  Copy live values into the scratch buffers each replay and commit state
  and clocks back to the live simulation. Reset, indexed reset,
  parameter changes through the existing in-place parameter API, and
  snapshot restoration remain outside capture. Keep the model topology
  and its owned parameter storage fixed throughout graph use. Compile
  again after changing topology, integration settings or replacing
  model-side tensors. Graph capture requires pure callbacks with static
  tensor shapes and no host synchronization or value-dependent Python
  branches. Report capture errors to the caller and retain the previous
  execution mode on failure. Profiling graph replay measures the entire
  control step under a single region. Use compiled mode for finer detail.

### Reuse

The implementation follows the fixed-address replay lifecycle in adjacent
mjlab `src/mjlab/sim/sim.py::create_graph` and `step`, and the per-stage
forward calculation in installed MuJoCo Warp `_src/forward.py`. Use PyTorch
[CUDA Graph capture and side-stream warmup](https://docs.pytorch.org/docs/stable/notes/cuda)
and the existing regional compiler. The graph uses scratch tensors so
capture can be repeated without advancing live state, and replay refreshes
base mass tensors even when snapshot loading replaces the base object.
There is no new simulation or compiler dependency.

### Unified verification

Run the user-owned script from the repository root. It retains independent
logs, source hashes and JSON reports under
`outputs/physics-optimization/<mode>.<suffix>/`.

```bash
bash tests/integration/verify_physics_optimization.sh all
```

The default heading checkpoint is the same one used in the CPU
experiment. A second argument overrides its path. Use `cpu` or `cuda`
to execute individual groups. CPU verification includes the generic
backend regression, compiler checks, viewer regression, training CLI
and matched eager/compiled profiles. The CPU budget check requires a
complete capture and mean physics time at most 120 ms.

CUDA verification includes the generic backend regression, compiled
and CUDA graph state/clock/fault comparisons, three 2,048-row physics
profiles, and two PPO updates per execution mode on Cruise. Override
`JSBLAB_PHYSICS_GPU_BATCH` to fit device memory. For comparable full batch
throughput, use the same batch size for all three modes. Compare PPO
collection time and steps per second together with the physics reports.
Compilation is excluded from the reported physics sample windows.
Estimated resources with cached packages are 5–15 minutes CPU and
2–6 GiB host RAM, and 5–20 minutes CUDA with roughly 4–10 GiB VRAM and
up to 8 GiB host RAM. Cold compilation or smaller VRAM can require
additional time or a smaller batch.

TST-439 checks XML graph equivalence (including mixed dimensions and
dependencies), multi-point wind, compiled aircraft parity and existing
CPU regressions. TST-440 measures the CPU target. TST-441 checks CUDA
compiler and graph parity, partial reset, changed mass, snapshot replay,
fault isolation and profile labels. TST-442 covers the train entry and
the three CUDA throughput measurements.

### Unified acceptance results (2026-12-22)

User-run evidence: `outputs/physics-optimization/all.R921pm/`.
All 16 checks in `status.tsv` passed and the overall status is Passed.
The run used working-tree sources based on `878715a`; before/after source
manifests match. Both generic backend suites passed all 256 methods with
no failures, errors or skips. The three compiler checks passed on each
device, including mixed XML table evaluation, fault isolation, changes
to mass, partial reset, snapshot replay and CUDA graph replay. Viewer
and train CLI regression checks also passed.

The evidence records an NVIDIA GeForce RTX 3060, PyTorch 2.14.1+cu130,
CUDA build 13.0 and CPython 3.10.12. Both CPU profiles use four
environments and all GPU profiles use 2,048. The Heading checkpoint,
seed 100, control period of 0.2 s, 15 rollout steps and 10 measured
steps after five warmup steps match across modes on each device.

| Device and mode | Mean physics ms | Median ms | P95 ms | Warmup s |
| --- | ---: | ---: | ---: | ---: |
| CPU eager | 206.07 | 205.00 | 213.34 | 0 |
| CPU compiled | 101.53 | 100.62 | 109.32 | 15.62 |
| CUDA eager | 588.94 | 588.65 | 602.86 | 0 |
| CUDA compiled | 213.15 | 212.06 | 229.95 | 26.85 |
| CUDA graph | 18.99 | 18.91 | 19.99 | 8.56 |

CPU mean physics time meets the 120 ms budget and is 29.9% below the
preceding 144.79 ms compiled capture. The current eager/compiled ratio
is 2.03, and the original 396.32 ms baseline/current ratio is 3.90.
The earlier aggregate XML, aerodynamic and compiled table costs
(41.81 ms) are now charged to Compiled / Aerodynamics (10.52 ms).
All five captures completed with zero physics or observation faults
and no altitude terminations. GPU compiled and graph task metrics and
mean rewards are identical. The CPU eager and compiled heading reward,
altitude and track MAEs match; action variations differ only slightly.

The CUDA graph/eager physics speed ratio is 31.01; the graph/compiled
speed ratio is 11.22. These are ratios of instrumented CUDA stream
intervals. Graph mode collects a single replay region, so the recording
overhead and attribution boundaries differ from nested eager/compiled
recording. The independent PPO measurements quantify the practical
end-to-end gain.

Each Cruise training run uses 2,048 environments, seed 42, two PPO updates
and 24 environment steps per update. All three runs produced
`model_1.pt` and an exported policy. The following arithmetic means
of collection and learning times use the existing TensorBoard
Performance scalars. Aggregate throughput is 98,304 environment
transitions divided by the sum of the two collection and learning
durations. Warmup precedes these measurements.

| Mode | Collection s/update | Learning s/update | Total s/update | Aggregate env steps/s | Warmup s |
| --- | ---: | ---: | ---: | ---: | ---: |
| eager | 12.6515 | 0.1427 | 12.7943 | 3,842 | 0 |
| compiled | 5.0285 | 0.1461 | 5.1746 | 9,499 | 7.75 |
| cuda-graph | 1.1038 | 0.1541 | 1.2580 | 39,073 | 8.79 |

Graph replay increases aggregate training throughput 10.17 times over
the current eager run and 4.11 times over regional compilation. Collection
alone accelerates 11.46 and 4.56 times, respectively. The training mean
reward and episode-length scalars match exactly across the three modes
for both updates. Startup compilation durations depend on the existing
cache. These runs establish short-run numerical and throughput acceptance
for the measured model and hardware. The 300-update learning behavior
and sustained browser-visible Actual RT remain separate observations.
TST-439–442 Passed.

## Automatic physics mode selection

CHG-112 · PRF-008 · VIS-032 · TST-443/444 · 2026-12-22

The unified CHG-111 evidence establishes a successful compiled CPU path
and CUDA graph path on the measured RTX 3060. Train and play now default
to `auto`.

- PRF-008. `Simulation.configure_physics` accepts representative controls
  and a mode. On CUDA, automatic selection attempts CUDA graph replay,
  then regional compilation, then eager. CPU attempts regional compilation,
  then eager. Existing explicit modes require their requested path. Test
  actual preparation on the isolated simulation using public PyTorch
  compiler and graph APIs. No Warp-specific driver version requirement
  applies to this backend. Retain the previous execution mode when a
  strict request fails. Validate the control tensor before selection.
- The compiler and graph become active only after successful warmup.
  If all optimized candidates fail, verify eager execution on scratch state.
  An error in the eager probe is surfaced to the caller. Preserve live
  flight state, mass, faults, clocks and profiler counters. Automatic
  fallback is startup-only; a runtime integration failure is surfaced
  without replaying a partially completed control step.
- VIS-032. Use one shared physics preparation entry for train and play.
  Record the requested mode, actual mode, total startup duration and
  fallback reasons. Viser Timing displays the selected backend and
  whether automatic fallback occurred. PPO preparation takes place under
  its inference-mode collection context on each rank. Direct standalone
  callers choose the automatic interface when representative controls
  are available.

The adjacent mjlab `src/mjlab/sim/sim.py::_should_use_cuda_graph`,
`create_graph` and `step` select the capture path during preparation
and otherwise execute standard backend operations. The PyTorch backend
uses the same startup selection lifecycle and its own capture probes.
The default eager statements in the historical CHG-110/111 sections
describe those increments before CHG-112.

### User verification

Run the updated unified script after development:

```bash
bash tests/integration/verify_physics_optimization.sh all
```

It repeats the prior CPU and CUDA regressions and adds forced startup
fallback checks, explicit-mode error propagation, invalid model and
input handling, and state isolation. The new default-mode play and
training commands omit the mode flag. CPU must select compiled and
complete the 120 ms mean budget check. CUDA must select CUDA graph
on the previously validated GPU. Explicit eager/compiled/graph
comparisons remain available in the same evidence directory. CPU
also performs a one-update four-row Cruise PPO smoke run in auto mode;
CUDA performs two PPO updates at the common configured batch size.

Allow approximately 5–20 minutes for CPU and 5–25 minutes for CUDA,
with cached or cold compiler artifacts depending on the host. The
expected resource envelope is 2–6 GiB host RAM for CPU and 4–10 GiB
VRAM plus up to 8 GiB host RAM for CUDA. The user runs the script.
Inspect `status.tsv`, `cpu-auto.json`, `cuda-auto.json`, the training
run metadata and the auto-selection logs. TST-443/444 and the
CHG-112 CPU performance gate use the evidence below.

### Automatic mode acceptance (2026-12-22)

The user's `outputs/physics-optimization/all.nN5qsY/` records 24
successful checks and overall Passed. Source manifests match, and
both 256-method backend suites, the four CPU and four CUDA compiler
checks, viewer, train CLI, Cruise and ported training regressions passed.
Forced startup fallback and strict-mode error tests passed.

| Default-mode workload | Effective mode | Physics mean ms | P95 ms | Startup s |
| --- | --- | ---: | ---: | ---: |
| CPU Heading, four rows | compiled | 99.95 | 101.98 | 8.93 |
| CUDA Heading, 2,048 rows | cuda-graph | 18.63 | 18.93 | 8.60 |

Both profiles completed with zero faults. The one-update CPU Cruise
training selected compiled in 18.16 s, and the two-update 2,048-row
CUDA Cruise run selected cuda-graph in 8.91 s. All four default-mode
entries recorded requested mode auto, the expected effective mode and
empty fallback lists. The two-update CUDA run attained 38,307 aggregate
environment transitions/s, calculated from collection and learning
durations, versus 3,813 for the matched eager run (10.05 times).
Both TST-443/444 and the CPU performance gate Passed.
