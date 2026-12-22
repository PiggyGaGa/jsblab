# Flight playback in the browser

Traceability: VIS-001–018, SCP-023, TST-372–388/398/399/405–409, CHG-072/073/076/077/085/086/093–095.

Run from the repository root. Install the optional viewer dependencies:

```sh
uv sync --locked --package jsblab --extra viewer
```

Start with the zero-action agent to inspect the scene and controls:

```sh
mkdir -p outputs
uv run --locked --package jsblab --extra viewer play Jsblab-Heading-C172P \
  --agent zero --viewer viser --device cpu --num-envs 2 --steps 2990 \
  --seed 100 --output outputs/viewer-session.json
```

Open the URL printed by Viser in a current WebGL browser. The viewer starts
paused. Click **Play** or **Step**. Charts and 3D share the Viser page,
port and WebSocket. For a remote session, forward the Viser port over SSH
and open the forwarded local address. Anyone with access to the Viser
session can see its live signals. The viewer runs
until Ctrl+C or the explicit step limit since the latest manual reset. Closing the
browser tab alone does not stop playback. At the current task's 5 Hz control
rate, 2990 steps are approximately ten simulated minutes.

### Episode and session limits

| Control | Default | Effect |
| --- | --- | --- |
| Training `--env.episode-length-s` | 59.8 s for Heading and Turn, 180 s for Cruise | Defines the training horizon independently of playback. |
| Play `--episode-length-s` | No timeout | A positive value enables per-environment time resets, rounded up to a control step. |
| Play `--steps` | Viser runs until interrupted. Headless runs 299 steps. | Stops the session independently of automatic episode resets. |

For continuous flight omit both play flags. Early terminations such as the
1,000 ft altitude deviation still apply. `--no-terminations` removes the
task's configured termination terms. It leaves explicit episode limits and
physics and observation fault handling active. Use
`--steps 299 --episode-length-s 59.8` to match Heading or Turn and
`--steps 900 --episode-length-s 180` to match Cruise.
The [tracking report](tracking-metrics.md) appears under `session_metrics`
in Viser session JSON and includes all simulated rows.

For an existing trained run, replace the path below with its actual directory
and set it in the same terminal as the subsequent commands:

```sh
JSBLAB_RUN_DIR="/absolute/path/to/your/run"
uv run --locked --package jsblab --extra viewer play Jsblab-Heading-C172P \
  --checkpoint-file "$JSBLAB_RUN_DIR/model_299.pt" \
  --viewer viser --device cuda:0 --num-envs 2 --steps 2990 --seed 100 \
  --output "$JSBLAB_RUN_DIR/viewer-checkpoint-session.json"
```

Use the existing TorchScript export with the same viewer:

```sh
uv run --locked --package jsblab --extra viewer play Jsblab-Heading-C172P \
  --policy-file "$JSBLAB_RUN_DIR/exported/policy.pt" \
  --viewer viser --device cuda:0 --num-envs 2 --steps 2990 --seed 100 \
  --output "$JSBLAB_RUN_DIR/viewer-export-session.json"
```

Keep the export under its original run directory with `run.json`. Checkpoint
and exported-policy task/model identity checks are unchanged. Use `--device
cpu` to inspect without CUDA. All configured environments execute the policy.
The viewer reads poses for a bounded subset.

## Display and controls

The main 3D viewport starts in **Attitude** mode. Each visible aircraft has a
fixed display slot with its actual orientation. The camera frames the group.
In **Playback → Scene**, select **Environment** for the trail and session
report. The selected label grows and shows `(selected)`. Switching between
visible environments keeps all aircraft, labels and the camera in place.
If there are more environments than slots, each ID maps to its remainder
modulo the slot count. For example, with three slots, selecting Env 4 replaces
Env 1 while Env 0 and Env 2 stay in place.
Use **Show only selected** to focus on one aircraft without resetting the batch.
Choose **Trajectory** to see physical ENU positions and the selected label and 3D trail.
Identical flights can overlap and distant neighbors can leave the camera view.
Each mode preserves its own orbit offset and Orbit/Top/Side preset.

The right-hand **Playback** tab contains simulation and scene controls.
Playback state and errors appear above the controls. Open **Timing** for
frame rate and real-time factor. The viewport has no separate charts or
telemetry tabs. To see a path, select **Trajectory** and advance at least
one control step. The scene keeps up to 2,000 points by default.

## Live analysis

Choose **Viser 3D**, **Live Analysis** or **Split** in the full-width
jsblab header. The divider resizes only the panes below the header.
All three views share one policy, simulation and selected
environment. Use **Playback → Scene → Environment** in 3D or split view to
change the selection. Analysis is read-only. The 3D client stays connected
and the signal buffer continues to fill across view changes.

Heading and turn tasks start with two charts. Targets are dashed, feedback
is solid, and the signed error at the cursor appears in the chart header.

| Target | Meaning | Feedback |
| --- | --- | --- |
| Target altitude above NED origin | Feet above the local north-east-down (NED) origin, positive upward. The fixed 5,000 ft command corresponds to a Down coordinate of −1,524 m. | RL Observations → Altitude above NED origin (ft) |
| Target ground track (clockwise from north) | Direction of horizontal ground velocity. North is 0°, east 90°, south 180° and west 270°. Wind can make the nose point in a different direction. | Position and velocity → Ground track (deg) |

The height reference stays fixed when the terrain elevation changes. Use
`Altitude MSL` for sea level and `Height AGL (configured terrain)` for ground
clearance. **Reset layout** restores the task charts. Search for `Target ground track` to
see its feedback and error in their original groups. Each signal appears
once in the list.

1. Click **Play** and switch to **Split**. Drag the vertical divider left or
   right, or focus it and use the arrow keys. Double-click it or press Enter
   to restore equal widths. The split ratio stays local to the current page
   across view changes. On narrow displays, use **Signals** to open the list.
   Search by English signal name, group or unit.
2. Pick a chart and click a signal, or drag it onto a chart. Drop on **+**
   to create a chart. Signals with different unit labels get separate axes
   in separate charts. For heading control, compare `Ground track` and
   `Target ground track (clockwise from north)` in degrees. Inspect
   `Ground track error` near a 0°/360° crossing.
3. Move the pointer over a chart for a synchronized time cursor. Click to
   lock it. Use the wheel to zoom and drag to pan. **Follow live** follows
   the latest sample. Double-click a chart or select **Fit** for the full buffer.
   These operations leave the simulator running.

The horizontal axis is elapsed simulation time since the viewer started.
Sampling occurs once per control step, including single steps. Pausing adds
no duplicates. **Window** shows occupancy of the selected environment's
rolling buffer (`cfg.viewer.flight_history_length`, default 300). **Sample**
continues increasing when the oldest point is evicted. At 5 Hz this retains
about 60 s, while **Follow live** initially shows the latest 15 s.
Automatic and manual resets break the line at an amber vertical marker and
preserve earlier samples. A paused manual reset adds a fresh state at the
same time. Selecting another environment clears the buffer and preserves
the layout. Missing values produce gaps. A slow browser can catch up from
the available window.
Ending play stops the service. There is no recording, file import or replay.

Common channels use the native telemetry described below. Available aircraft
subsystems, observations, targets, actions, clipping flags, reward terms and
metrics depend on the task. **RL Targets** lists task commands.
**RL Observations** retain the agent's units and
transformations, so `Roll` may appear in radians there and degrees under
**Attitude**. **RL Actions**, **RL Processed actions** and **RL Clipping**
show action inputs, processed commands and clipping flags. **RL Reward**
is the step total. **RL Reward rates** shows weighted terms before optional
timestep scaling. **RL Metrics** shows task metrics. Search for `RL` alone
to limit the list to these eight groups. **Commands** and **Actuators**
remain unprefixed because they report simulator inputs and physical responses.
Rewards, metrics and actions
describe the completed transition. A reset state excludes the previous
episode's transition. Targets and observations describe the current state.

New tasks work with the existing manager names and indexed components.
The **RL** prefix appears only in the UI. Configuration keys remain unchanged.
To give vectors English labels and units, supply one pair per component in
the task configuration. Use keys of the form `Targets/<command>` and
`Observations/<group>/<term>`. For example, a two-component command can use

```python
cfg.viewer.signal_names["Targets/track"] = (
    ("Target altitude above NED origin", "ft"),
    ("Target ground track (clockwise from north)", "deg"),
)
```

Use `cfg.viewer.signal_comparisons` for optional default charts. Each entry
references existing channels by group and display name in target, feedback,
optional error order. Choose matching units and physical reference frames.

```python
cfg.viewer.signal_comparisons["Ground track"] = (
    "Targets/Target ground track (clockwise from north)",
    "Position and velocity/Ground track",
    "Observations/Ground track error",
)
```

Missing, ambiguous or unit-mismatched pairs are skipped. Without any
available pairs, the viewer keeps its general flight charts. The error
comes from the task, preserving its angle wrapping and sign convention.

Unmatched label counts fall back to indexed names. Observation and target
vectors above 128 elements are omitted to avoid streaming images and large
feature maps. Multi-dimensional groups that cannot be separated by term
use the group name. No task ID or aircraft-specific code is required.

## Session telemetry

The session JSON includes a final snapshot of the selected environment under
`flight`. The viewer reads this data when producing the session summary.

### Units and reference frames

- Angles/rates use degrees and degrees/second; physical distances use metres,
  speeds metres/second, mass kilograms and atmospheric quantities SI units.
- Heading describes the nose direction; ground track describes horizontal
  motion. True airspeed uses the backend's wind-relative velocity; ground speed
  is horizontal ground-relative speed. CG climb rate is positive upward and
  includes the backend's moving-CG position-rate correction when supplied.
- Local up is height above the NED origin. MSL altitude uses the physical
  environment origin; AGL uses its configured terrain height. These reference
  values do not come from the visual grid.
- Low-speed angle of attack/sideslip, zero-horizontal-speed track, singular
  Euler heading/roll and nonfinite readings use JSON `null`. Missing wind/environment
  readers do not imply still air or a known MSL altitude.
- Missing physical actuator response, thrust/power, battery, force/moment,
  acceleration/load factor and contact feedback are unavailable. No inferred stall
  warning or common flight-envelope threshold is introduced.
- The piston profile registers absolute rotor RPM and each tank's contents/
  held fuel flow through aircraft-owned metadata. The viewer has no C172-name
  branch. Other profiles can declare named subsystem channels through
  `EntityCfg.telemetry_channels` / `get_telemetry_channels(runtime)`.

## Scene and playback options

- C172P uses the visual declared by its aircraft descriptor. Models without a
  visual declaration use the generic aircraft with an orange nose and blue
  wings/tail. Attitude mode uses fixed display positions. Trajectory
  mode uses actual ENU position. Both show physical orientation.
- Any registered aircraft can declare its visual through its resource XML.
  The common aircraft entity configuration resolves the mesh independently
  of the propulsion profile. All registered tasks use the existing
  `play <task-id> --viewer viser` entry point. Static imported meshes use
  the same Viser conversion and scene lifecycle. See the
  [asset guide](../packages/jsblab/src/jsblab/asset_zoo/README.md) for
  descriptor and registration examples.
- Scene axes are X east, Y north, Z up. The grid is the local navigation-origin
  plane, not reconstructed terrain or an absolute-height reference.
- **Play/Pause** toggles playback. **Step** advances one control interval while
  paused (0.2 seconds for this task), not one RK4/physics substep.
- **Reset Environment** resets the batch and clears the selected trajectory.
  Automatic episode resets and environment switches also start a new trail.
- **Speed** retains mjlab's Slower / 1x / Faster controls. The display reports
  actual real-time factor and capped scheduling when the host cannot keep up.
- **Environment** selects a row to view without resetting or changing its physics.
- **Trajectory follow** is available in the optional central Trajectory mode and translates its
  camera with the aircraft while preserving your orbit offset. Disable it for
  a fixed world view. **Reset camera** and view presets affect only the active
  mode. **Clear trajectory** clears the scene trail without changing physics.
- A transition fault pauses playback and appears in the status panel. Inspect
  the error and reset to recover. Close with Ctrl+C in the terminal.

The initial version refreshes the scene at 30 Hz but uses actual control-step
poses, so a 5 Hz task has visibly stepped motion. The viewer does not alter
the task clock to smooth the picture. Task configuration can customize the
existing `cfg.viewer.env_idx`, `max_extra_envs`, `distance`, `azimuth`, `elevation`, `lookat`,
`origin_type`, plus flight `aircraft_scale` and `trail_max_points`.
`flight_scene_mode` selects the initial display mode; `attitude_distance`
controls only the attitude view, independently of trajectory `distance`.
Use `--num-envs 4 --max-extra-envs 3` to display four independent flights.
The default limit is two extra aircraft. Zero requests one aircraft.
For larger wingspans, increase `cfg.viewer.attitude_spacing` (default 16 m
before applying `aircraft_scale`). This changes only the Attitude layout.
Manual reset clears camera caches and the trail. Switching rows
restarts the selected trail and preserves the camera. Trajectory follow
continues with the new aircraft's subsequent motion. Use **Reset camera**
to center a distant selection.
Automatic episode resets start a new trail while preserving the
chosen viewing mode and orbit.

Interactive JSON output is a `jsblab-viewer/v1` session record, not an evaluation
report: manual resets and controls change rollout conditions. Keep using
`--viewer none` (the default) for policy/baseline comparisons and acceptance
metrics. No training or parameter update occurs in either play mode.

## Diagnosing Actual RT

Open **Playback → Timing**. Actual RT is completed control steps per wall
second multiplied by simulated seconds per step. Server FPS counts Viser
sync passes. The browser's WebGL frame rate is separate. A 5 Hz controller
can advance at 1× with only five distinct poses per second. The real-time
factor uses a short window of at least 0.5 seconds, so watch several updates
at **1x**. Pausing and resuming starts a fresh measurement window.

With a 0.2 s control period, 1× gives a 200 ms budget per batch. Sustained
0.51× corresponds to about 392 ms of elapsed wall time per completed batch.
The batch advances all aircraft together. One step runs 12 physics substeps
and four RK4 stages per substep. The 48 batched stage evaluations include
mass properties, propulsion and aerodynamics. Many small PyTorch operations
can be expensive for a small batch. The earlier zero-wrench throughput
benchmark omits those aircraft systems and cannot establish C172P timing.

Use the displayed session means and the `host_ms_per_step` object in the
optional session JSON to distinguish sources of cost.

| Entry | Work measured |
| --- | --- |
| Policy + obs | Fetch current observations and evaluate the selected agent. |
| Physics | Native batched runtime step including the integrator and aircraft model. |
| Env overhead | Remaining environment and wrapper work, rewards, observation updates, resets and policy state handling. |
| Checks + scene | Fault checks, pose and center-of-gravity readback, and scene submission. |
| Analysis | Signal collection, serialization and Viser GUI submission on the control step. |
| Viewer sync | Running frame updates including cameras, trail and status, amortized over steps. |

These are host wall times. They exclude scheduler sleep and browser drawing.
CUDA kernels are asynchronous and later readbacks may include pending GPU
work. The default host timers add no device synchronization. Compare CPU first.
If Physics alone exceeds the budget, reducing scene detail cannot restore
1× by itself. If display costs dominate, compare one visible aircraft against
four at the same batch size. A low first reading after loading or pausing
does not establish a sustained bottleneck.

For a user-run comparison, click **Play** at 1× in each session. Allow
1–5 minutes total on CPU and up to 4 GiB RAM with dependencies cached.
The same four-environment baseline runs with one and four visible aircraft.
Keep the browser visible and compare the two JSON files after completion.

```bash
mkdir -p outputs/flight-viewer
for extra in 0 3; do
  uv run --locked --package jsblab --extra viewer play Jsblab-Heading-Trim-C172P \
    --agent zero --viewer viser --device cpu --num-envs 4 --seed 100 \
    --max-extra-envs "$extra" --steps 60 \
    --output "outputs/flight-viewer/timing-extra-$extra.json"
done
```

### Physics Breakdown

Open **Playback → Timing → Physics Breakdown** and click **Record 60 steps**.
Click **Play** or advance with **Step**. Five complete control steps warm up
the runtime. The next 60 update the breakdown, which stays visible until a
new capture. Pause suspends progress. **Stop recording** retains complete
samples. Changing the selected aircraft leaves the measured batch unchanged.

The top bar marks the most expensive operation by **self time**. Each row
shows mean calls, milliseconds and share per full batch step. For example,
the time spent interpolating a table is charged to **Table lookup** and
excluded from **XML expressions**. A single packed lookup can evaluate
several tables. For RK4 with 12 substeps, expect 48 rigid-body evaluations
and 48 **Stage rotation** evaluations. This matrix is shared by the consumers
of one stage. XML models with a pure feedforward control map can report one
**Flight controls** evaluation for the entire held command. State-dependent
actuators and aerodynamic forces keep their own update rates.
**RK4 integration** covers the remaining integration work. Models contribute
their actual component names and operations. A missing row means no such
operation was observed. Use the largest absolute times to prioritize changes.

CPU uses host elapsed time. CUDA events time the simulation stream, including
possible idle gaps, with one wait at the end of each sampled step. Both
methods add overhead. The headline Physics timer includes the outer runtime
and spans the session. The breakdown covers the sampled backend steps only.
Validate any speedup again with recording disabled at the same batch size.

For a short CPU capture without the viewer, allow 15–60 seconds and roughly
1–3 GiB RAM with dependencies installed. Substitute any registered task and
its policy arguments to measure a different workload.

```bash
mkdir -p outputs/physics-profile
uv run --locked --package jsblab play Jsblab-Heading-C172P \
  --agent zero --device cpu --num-envs 4 --seed 100 --steps 15 \
  --physics-warmup-steps 5 --physics-profile-steps 10 \
  --output outputs/physics-profile/zero-cpu.json
```

The same options work with `--extra viewer` before `play` and `--viewer viser`
after the task ID. The latest capture appears in `physics_breakdown` in the
session or evaluation JSON with device, dtype, model, batch size, physics
period, decimation, sample counts, mean, median, p95 and sorted phases.
The rollout continues after capture. Check `complete` and `measured_steps`
when ending early. With no capture the field is absent.
See the [backend API](../packages/jsbsim_torch/README.md#physics-profiling)
for custom regions and PyTorch traces.

### Compiled physics

The default `--physics-mode auto` applies to any registered play or train
task. It attempts CUDA Graph on a CUDA device, then compiled physics if
capture fails. On CPU it starts with TorchInductor. If compilation fails,
the runtime probes eager execution on isolated state before selecting it.
The explicit `compiled`, `cuda-graph` and `eager` modes select exactly
one execution path. Startup errors in explicit modes propagate to the
caller. Automatic selection only runs before the rollout.

For a first CPU
run, allow 1–5 minutes for compilation, 2–6 GiB RAM and room for the
PyTorch compiler cache. A working C++ toolchain is needed on Linux.
The same model and batch shape can benefit from a warm cache.

```bash
mkdir -p outputs/physics-profile
TORCHINDUCTOR_COMPILE_THREADS=2 \
uv run --locked --package jsblab --extra viewer \
  play Jsblab-Heading-C172P --agent zero --viewer viser \
  --physics-mode compiled --device cpu --num-envs 4 --max-extra-envs 3 \
  --seed 100 --steps 150 --output outputs/physics-profile/viser-compiled.json
```

Use the same agent, checkpoint, seed and number of visible aircraft for
both modes. Start **Play** at 1×. Leave **Record 60 steps** off when
measuring sustained playback. Repeat with `--physics-mode eager` and
a different output file. Compare `host_ms_per_step.Physics` and observe
Actual RT separately. The warmup uses an isolated tick before the server
opens. Timing shows warmup seconds and the number of compiled regions.
The JSON field `physics_compilation` contains these region names, the
backend and the Torch version when compilation succeeds.
`physics_mode_requested` records the configured mode and `physics_mode`
records the effective mode. `physics_execution` also records startup time
and each fallback reason. Training writes the same fields in `run.json`.

In a separate breakdown capture, **Compiled / Aerodynamics** combines the
XML expression graph, table lookups, coefficient properties and load
reduction. **Compiled / Propulsion loads** includes the engine, propeller
and shaft computations. Compare each fused cost with the corresponding
eager regions. Compiler regions can contain multiple generated kernels.

On CUDA, `--physics-mode cuda-graph` additionally captures the complete
control step over fixed-address buffers. The recorded mode is displayed
in Timing and JSON. The breakdown attributes replay to one
**CUDA graph replay** region. To inspect individual phases use
`--physics-mode compiled`.

A short GPU training comparison can use the same mode flag as play.

```bash
uv run --locked --package jsblab train Jsblab-Cruise-C172P \
  --gpu-ids '[0]' --env.scene.num-envs 2048 --agent.seed 42 \
  --agent.max-iterations 2 --agent.num-steps-per-env 24 \
  --post-train-eval-steps 0 --physics-mode compiled
```

See the [unified comparison procedure](../requirements/31-physics-profiling.md#unified-verification)
for cold start, numerical checks and CUDA graph evaluation.

## User-run checks

```sh
bash tests/integration/verify_flight_viewer.sh
```

This uses CPU and an ephemeral loopback Viser port, without a browser or PPO
training. Allow 1–5 minutes and up to 4 GiB RAM after dependency downloads.
Logs, source snapshots, installed versions and a headless evaluation report
are saved under `outputs/flight-viewer/cpu.<suffix>/`. TST-372–374 remain
**Pending user execution** until results are provided.

TST-375 browser review: inspect a known level/turn attitude, trail direction,
pause/Step/Play/speed, orbit/follow, manual and automatic reset, environment
switching, trajectory clearing, checkpoint/export loading and Ctrl+C cleanup.
Allow 5–10 minutes of manual interaction; start with two environments. For
CUDA policy playback, budget roughly 1–3 GiB VRAM and up to 4 GiB host RAM;
these are planning estimates, not measured viewer performance. Record the
session JSON and observations/screenshots alongside the source run. Status:
**Pending user execution**. See [the adaptation contract](../requirements/27-flight-viewer.md).

For the playback layout check, restart `play` and confirm that only **Playback**
appears beside the scene. Switch environments, step once, and check the trail
in **Trajectory**. The CPU script also exercises standalone plot and telemetry
components separately from the active viewer.

For TST-412/413, allow 2–5 minutes with a WebGL browser and up to 4 GiB host
memory. Use the [random-start preview and browser checklist](../requirements/27-flight-viewer.md#online-signal-analysis-chg-096).
The automated TST-410/411/413 results go into `live-analysis.log` and `viewer.log`
under the same evidence directory. Browser observations are recorded manually.
