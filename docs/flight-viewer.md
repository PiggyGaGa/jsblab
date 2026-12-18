# Flight playback in the browser

Traceability: VIS-001–015, SCP-023, TST-372–388/398/399, CHG-072/073/076/077/085/086.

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

Open the URL printed by Viser in your browser. The viewer starts
paused; click **Play** or **Step**. For a remote machine, forward the printed
service port with SSH and open the forwarded local address. The viewer runs
until Ctrl+C or the step limit since the latest manual reset. Closing the
browser tab alone does not stop playback. At the current task's 5 Hz control
rate, 2990 steps are approximately ten simulated minutes.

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
cpu` to inspect without CUDA. Rendering transfers the selected row's pose to
the browser; all configured environments still execute the selected policy.

## Display and controls

The main 3D viewport starts in **Attitude** mode: the aircraft stays at a fixed
display origin and shows physical orientation against ENU axes. World movement
and history length do not move its camera. Open **Playback → Scene → Display**
and choose **Trajectory** to see actual world motion and the retained 3D trail.
Each mode preserves its own orbit offset and Orbit/Top/Side preset. The glyph
is not a second simulated aircraft; native position/state are unchanged.

Two spatial trajectory panels share the left docked column: 2D East–North on
top and 3D East–North–local-up below it. Both use native Viser `add_plotly`
components. Central aircraft attitude remains fixed while these plots show
actual world movement. Flight readouts/controls are docked right. Use native
drag/docking/minimize controls and the plot's expand affordance for a larger
view. There is no custom viewer frontend.
The common flight display is independent of task targets and rewards:

| Tab | Contents |
| --- | --- |
| Flight | Aircraft, selected environment/episode, simulation time/policy, native read-only attitude/body-rate components and numerical health. Full model identity is folded under Identity. |
| Controls | Read-only manager input, processed command sliders when bounded and clipping flags; held model inputs and separately registered actuator feedback. Input is after any VecEnv wrapper clipping. |
| Systems | Native read-only wind/air, atmosphere, mass/CG and subsystem readings. Fuel contents use progress bars only with actual tank capacity. |
| 2D spatial trajectory (independent panel) | East versus North in metres, connected in sample order; equal physical axis scale, oldest retained point and current-position markers. Turns/loops remain paths rather than sorted x values. |
| 3D spatial trajectory (independent panel) | East/North/local-up in metres with physical axis proportions; independent zoom/orbit and Fit control. Local up is relative to the NED origin, not an AGL/MSL inference. |
| History (auxiliary page on the right) | mjlab's attribute-series selector and bounded North/East/local-up/ground-speed histories. X is relative control-sample index, not spatial position or seconds. Current position/speed readouts are folded on Flight. |
| Playback | Shared playback controls, environment/camera/trajectory settings, Orbit/Top/Side camera presets and folded timing/FPS diagnostics. |

No task-target, reward, tracking-error or success-rate panel is instantiated.
Plots collect once per selected control sample, including paused single steps;
resetting or switching environments clears history. The optional session JSON
includes the last selected physical snapshot under `flight`.

The viewer extra now includes Plotly. After updating, stop the old play process,
sync the extra and restart play with `--extra viewer`; refreshing an old process
does not load the new Python implementation. Plotly's packaged JavaScript is
sent by Viser's existing component, so initial page loading can take longer.
The viewer starts paused with one position marker; click Play or Step at least
once to create a path segment.

Spatial charts share the native world's bounded trail (default 2000 points).
The oldest visible marker is the oldest retained point, not necessarily the
original episode start. Every control sample is recorded, while normal chart
redraws are limited to 2 Hz by `trajectory_plot_hz`. Row/episode/clear boundaries
refresh immediately; per-chart Fit buttons reset only that chart's navigation.
Plot navigation persists during regular updates. The native Plotly mode bar
provides zoom/pan/orbit controls without changing simulation or central camera.

Units/reference meanings:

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
  Euler heading/roll and nonfinite readings show N/A. Missing wind/environment
  readers do not imply still air or a known MSL altitude.
- Missing physical actuator response, thrust/power, battery, force/moment,
  acceleration/load factor and contact feedback show N/A. No inferred stall
  warning or common flight-envelope threshold is introduced.
- The piston profile registers absolute rotor RPM and each tank's contents/
  held fuel flow through aircraft-owned metadata. The viewer has no C172-name
  branch. Other profiles can declare named subsystem channels through
  `EntityCfg.telemetry_channels` / `get_telemetry_channels(runtime)`.
- Native numeric/vector/boolean/text components are read-only. Command sliders
  use actual finite processed-command limits. Energy bars require declared
  bounds; fuel uses the selected row's actual capacity through
  `get_telemetry_bounds(runtime, env_idx)`. Other profiles can declare static
  channel `bounds`. Unknown/degenerate/nonfinite ranges produce numeric-only
  readings. Out-of-range actual values remain visible numerically, with the
  bounded graphic hidden and an explicit status, rather than being clamped.

- C172P uses the visual declared by its aircraft descriptor. Models without a
  visual declaration use the generic aircraft with an orange nose and blue
  wings/tail. Attitude mode uses display-only zero translation. Trajectory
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
  mode. **Clear trajectory** clears the shared native/2D/3D spatial trail; it
  does not clear auxiliary attribute histories or change physics.
- A transition fault pauses playback and appears in the status panel. Inspect
  the error and reset to recover. Close with Ctrl+C in the terminal.

The initial version refreshes the scene at 30 Hz but uses actual control-step
poses, so a 5 Hz task has visibly stepped motion. The viewer does not alter
the task clock to smooth the picture. Task configuration can customize the
existing `cfg.viewer.env_idx`, `distance`, `azimuth`, `elevation`, `lookat`,
`origin_type`, plus flight `aircraft_scale` and `trail_max_points`.
`flight_scene_mode` selects the initial display mode; `attitude_distance`
controls only the attitude view, independently of trajectory `distance`.
Manual reset/row switches clear camera caches and plot/trail histories.
Automatic episode resets start new plot/trail histories while preserving the
chosen viewing mode and orbit.

Interactive JSON output is a `jsblab-viewer/v1` session record, not an evaluation
report: manual resets and controls change rollout conditions. Keep using
`--viewer none` (the default) for policy/baseline comparisons and acceptance
metrics. No training or parameter update occurs in either play mode.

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

CHG-073 adds TST-376–378 to the same script and TST-379 manual review of the
tabs, data meanings, selected-row/episode resets and camera presets described
above. Allow the same CPU 1–5 minute planning budget after downloads. These
new checks remain Pending user execution even if the earlier viewer ran
successfully. Package license/notice review TST-380 is manual and adds no
executable licensing test.

CHG-076 adds TST-381–383 and `test_flight_display.py` to the same CPU script.
TST-384 manual review: grow a long trajectory while confirming Attitude remains
readable; switch modes and retain separate orbits, arrange/minimize panels,
check read-only values/sliders/capacity bars/N/A and reset/selection cleanup.
Allow 5–10 minutes of manual interaction; all new checks are Pending user
execution. CHG-077 supersedes the former Plotly deferral and left attribute-panel
layout with native Plotly spatial panels. Custom aviation gauges and a second
custom viewer viewport remain outside scope.

CHG-077 adds `test_spatial_trajectory.py` (TST-385–387) and expands the real Viser
service test. The same user-run script writes synthetic loop-fixture evidence
`trajectory-2d.plotly.json` / `trajectory-3d.plotly.json`, alongside logs and
source/package records in `outputs/flight-viewer/cpu.<suffix>/`. These are figure
fixtures, not policy-quality results. Allow 1–5 minutes on CPU/up to 4 GiB RAM
after downloads, with no training. TST-388 is a separate 5–10 minute browser
review of actual spatial paths, independent interaction/Fit, pause/step,
reset/clear/row switch and central attitude stability. All new runtime/manual
acceptance is Pending user execution. Earlier run results retain their scope.
