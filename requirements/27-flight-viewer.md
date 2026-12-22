# Native flight Viser viewer

## Independent spatial trajectory panels (CHG-077)

This section supersedes CHG-076's placement of attribute histories in the left
panel and its deferral of Plotly. The user explicitly authorizes Plotly as a
viewer-only optional dependency on 2026-12-14. Central Attitude display and
task-independent data semantics remain unchanged.

| ID | Requirement | Acceptance |
| --- | --- | --- |
| VIS-011 | Add two independent native Viser panels using add_plotly: 2D East–North and 3D East–North–local-up spatial paths. Preserve chronological path order, loops, equal physical scales and a distinct latest marker. Label the first retained point honestly after history truncation. Keep attribute time series on an auxiliary History page and central 3D Attitude fixed. | TST-385/387/388: figure coordinates/types/order, equal metric axes, known markers, real Viser Plotly handles, separate panel layout and browser review. |
| VIS-012 | Share the existing bounded ENU FlightTrail across native scene/spatial charts. Retain every control-sampled point while throttling normal Plotly updates independently (default 2 Hz wall time). Immediately refresh context resets/selection/clear, clear cross-episode connections, preserve plot navigation within context and support per-plot Fit actions via a main-thread queue. Keep Plotly optional and lazy for headless/core use. | TST-386/387/388: generation/revision tracking, bounds, throttle/dedup, reset/clear/row boundaries, navigation revisions, queued per-plot fit, cleanup, optional dependency and service checks. |

Status: **Pending user execution**, TST-385–388. Metadata/static checks are
separate from runtime acceptance.

### Source reuse and adaptation

Consulted `../mjlab/src/mjlab/viewer/viser/{overlays,term_plotter,viewer}.py`.
The checkout and hashes are recorded in
`references/spatial-trajectory-mjlab-source-2026-12-14.*`. Keep mjlab's complete
attribute-history plotter, tab lifecycle and cleanup. The adjacent viewer has
no applicable spatial Plotly panel, so the necessary flight adaptation composes
Viser's public `add_panel`/`add_plotly` with Plotly graph_objects Scatter and
Scatter3d. No frontend, renderer, map, simulated aircraft or task path is added.

Public references: [Viser GUI API](https://viser.studio/main/api/core/gui_api/),
[Plotly metric axes](https://plotly.com/python/axes/),
[3D axis aspect](https://plotly.com/python/3d-axes/) and
[view persistence](https://plotly.com/python/reference/layout/).
2D uses East as x and North as y, with equal metres-per-unit. 3D uses East,
North and `-position_ned.z`, with data-proportional axes. Local up is relative
to the navigation origin, not an inferred MSL or AGL quantity. Start/current
markers use the oldest retained and newest points respectively; the former
is not claimed to be the original episode start after truncation.

`flight_trajectory.py` consumes the existing FlightTrail. Root playback passes
that exact trail into FlightPanel; a standalone FlightPanel can use an owned
fallback populated from its existing physical position readings. Plot refresh
does not evaluate task terms or advance the simulator. Added trail revision
and generation counters are presentation-only metadata, preserving existing
sampling/deduplication/reset semantics. A clear-and-refill in the same episode
also changes generation, so plots reset their navigation context correctly.

Two dockable panels share a left column; the 3D panel is stacked below 2D.
Native panel and Plotly controls provide expand, move, zoom and rotate. The
History tab on the right keeps North/East/local-up/ground-speed attribute
series. Fit buttons enqueue one chart's navigation reset without stepping
physics or resetting the other chart. Explicit x/y-axis and scene uirevision
values preserve user navigation despite Viser's root revision preservation.

Normal rendering is limited by `ViewerConfig.trajectory_plot_hz` (2 Hz by
default); row/episode/clear context changes and Fit actions bypass that limit.
All control points are still retained up to `trail_max_points`. Paused redraws
without new data send no new figures. Clearing the shared spatial trail clears
both Plotly paths and the optional native world trail, leaving attribute
histories intact until their existing reset/row lifecycle clears them.

`plotly` is added only to jsblab's `viewer` extra without an exact install pin.
uv.lock records Plotly 7.2.0 and its resolved dependencies as metadata, not
runtime validation or an installation compatibility requirement. No dependency
sync/install, plot generation, project import, server or test was run by the
assistant. Headless imports do not require Plotly. Viser delivers Plotly's
packaged JavaScript through its existing component; no custom CDN integration.
Browser Plotly updates add serialization/rendering work, which is why spatial
charts use a lower display rate than the physics/control clock. No performance
or browser-rendering pass is claimed before user execution.

### User-run verification

```sh
uv sync --locked --package jsblab --extra viewer
bash tests/integration/verify_flight_viewer.sh
```

The script adds test_spatial_trajectory.py and extends the existing native
Viser service test. CPU only, no training or trained-policy load, approximately
1–5 minutes after downloads and up to 4 GiB host RAM. Output remains
`outputs/flight-viewer/cpu.<suffix>/`; the spatial tests also write
`trajectory-2d.plotly.json` and `trajectory-3d.plotly.json` there. These artifacts
and Python/service passes do not replace the separate TST-388 browser review.

Manual review: open normal viewer play with `--extra viewer`, confirm both
spatial panels and central fixed attitude; inspect a turn/loop and altitude
change, pan/zoom/rotate each plot, grow history, use independent Fit actions,
pause/step, clear/reset/switch rows, and inspect auxiliary attribute History.
Allow 5–10 minutes; existing device/RAM/VRAM play estimates apply, with extra
browser memory/WebGL work for Plotly. All new runtime/manual checks are Pending
user execution. Existing failed and passed historical records retain their
original source/configuration scope.

## Separate attitude, position and native readouts (CHG-076)

| ID | Requirement | Acceptance |
| --- | --- | --- |
| VIS-008 | Default to an Attitude-only display: keep the glyph at the display origin, retain its physical orientation, hide world grid/trail and use an independent attitude camera distance. Preserve actual positions and bounded world trajectory for a selectable Trajectory mode. Save per-client orbit offsets and presets separately for the two modes. Mode selection is presentation only. | TST-381/383/384: very large flight displacement cannot move/resize the attitude glyph through camera-follow logic; mode changes retain actual data/orientation and restore independent camera offsets without stepping physics. |
| VIS-009 | Use existing Viser read-only numeric/vector/boolean/text components for current readings. Use command sliders only with declared finite bounds, and energy progress bars only with valid declared ranges/capacities. Preserve actual out-of-range numbers, hiding the misleading bounded graphic. Missing/invalid readings remain N/A; never make up a percentage or actuator response. | TST-382/383/384: read-only component calls, valid/invalid/changed ranges, selected-row fuel capacities, unknown values, NaN, stale feedback and JSON-safe metadata. |
| VIS-010 | Move position/ground-speed plots to a native dockable panel independent of the 3D viewport. Reuse the complete mjlab ViserTermPlotter and its filter/selection/history/cleanup; add only a public initial-selection helper. Keep native docking/minimize/resize controls and existing task separation. | TST-383/384: real Viser panel/plots/widgets, visible initial plot selection, reset/row history boundaries, native lifecycle and no unrelated backend imports. |

Status: **Pending user execution**, TST-381–384. Earlier browser operation and
the original Failed cpu.lSE1Pg script are unchanged historical evidence; no
rerun result is inferred from this new implementation.

### Reuse and capability boundary

`../mjlab/src/mjlab/viewer/viser/{term_plotter,overlays,viewer}.py` and
`viewer/viewer_config.py` remain the source references. Checkout/file hashes
are recorded in `references/flight-display-mjlab-source-2026-12-13.*`.
The copied plotter retains its applicable functionality; `set_enabled(names)`
uses the existing checkbox/state/plot lifecycle to show flight plots initially.
Default behavior for existing reward/metric callers is unchanged.

The installed SDK metadata inspected during preparation is Viser 1.1.1.
Use the public `GuiApi.add_panel`, main-panel placement and PanelHandle docking,
width, minimize and removal APIs, plus `add_number`, `add_vector3`,
`add_checkbox`, `add_text`, `add_slider`, `add_progress_bar` and `add_uplot`.
Reference: [Viser GUI API](https://viser.studio/main/api/core/gui_api/) and
[panel handles](https://viser.studio/main/api/handles/gui_handles/).
No exact installation pin, compatibility branch, new dependency or custom
frontend is added. Runtime acceptance of these APIs is the user's service test.

`flight_widgets.py` is composition/update glue for those existing components,
not a new gauge renderer. Numeric/component values are read-only. Missing
inputs do not expose the hidden initialization value zero. Scalar limits are
display metadata, not inferred flight-envelope or safety thresholds.
`EntityCfg.get_telemetry_bounds(runtime, env_idx)` supplies optional row-dependent
ranges; shared piston metadata uses the public fuel-bank capacity reader.
`FlightTelemetryChannelCfg.bounds` supports declared static ranges for other
profiles. Action sliders read public processed-command bounds. Invalid or
degenerate/nonfinite bounds produce a numeric-only display, never fabricated
limits. Range metadata in session snapshots is finite or None.

The main 3D viewport defaults to Attitude at `ViewerConfig.attitude_distance`
(20 display metres). Physical orientation is shown against ENU reference axes,
but displayed translation is zero. Actual world position remains in native
state, telemetry and the trajectory buffer. The trajectory mode uses the
existing `distance`, follow/free camera and world geometry. User orbit offsets
and view presets survive mode switches separately. Manual reset clears camera
caches. VIS-017 preserves them across row switches. Camera fitting ignores trail length.

The right control panel and left Position and speed panel use native docking
and minimize controls. Four existing position/speed series start enabled. The
current position/speed readouts are folded in that panel; x remains a relative
control-sample index. Curves and numeric readings do not change policy calls,
physics/control clocks, contacts, wind sampling or training/headless behavior.
Shared GUI mode/row selection remains server-wide; camera offsets are per client.

Same-page dual independent 3D viewports, artificial horizon/compass/speed-tape
widgets, XY navigation maps, Plotly dashboards and custom SVG/HTML gauges are
outside this change. Task goals/rewards/errors/success panels remain deferred.

### User-run checks

Run `bash tests/integration/verify_flight_viewer.sh` from the repository root.
It adds `test_flight_display.py` to existing viewer/panel/backend checks and
extends the real loopback Viser service case for docking, read-only controls,
capacity bars, active plots and scene switching. No PPO training or trained
checkpoint load is required. Allow 1–5 minutes after downloads and up to 4 GiB
RAM on CPU; logs/source evidence go to `outputs/flight-viewer/cpu.<suffix>/`.
The assistant runs no tests, browser, viewer, simulation or policy rollout.

TST-384 manual review: fly long enough to grow history, confirm the Attitude
glyph stays readable, arrange/minimize the position panel, inspect actual
positions/curves, switch Trajectory/Attitude and preserve orbit views, verify
native input controls are read-only and N/A/ranges remain truthful, then check
reset/selection and cleanup. Allow 5–10 minutes; use existing two-environment
play commands in [the viewer guide](../docs/flight-viewer.md).

## Common flight panel extension (CHG-073)

| ID | Requirement | Acceptance |
| --- | --- | --- |
| VIS-005 | Provide task-independent Flight, Controls, Systems, History and Playback tabs. Display aircraft/model, selected row/episode/time/policy, attitude/body rates, position and referenced altitudes, ground/air velocity, control processing and numerical health. Keep task goals, rewards, errors, success metrics and task plots outside this panel; do not instantiate a task panel in this change. | TST-376/378/379: task-manager access is forbidden during pure telemetry reads; actual viewer setup uses only common flight panels and preserves playback/headless behavior. |
| VIS-006 | Reuse native readback and aircraft-configured named state bindings. Distinguish heading/track, air/ground speed, local/MSL/AGL height and action-manager input/processed command/physical response. Nonfinite, absent or undefined quantities show N/A. Low-speed air angles and zero-horizontal-speed track are undefined; Euler heading/roll are undefined at the display's gimbal threshold. | TST-376/377: known nonzero wind, altitude datums, low speed, missing readers/bindings, affine scaling versus clipping, fuel/rotor metadata and reset action clearing. No default zero for missing physical feedback. |
| VIS-007 | Reuse mjlab's actual ViserTermPlotter selector, bounded history, lazy plots and cleanup. Reuse the overlays tab lifecycle with a native reader, not reward/metric managers. Lazy-load retained MuJoCo exports so generic plotting adds no MuJoCo/mjviser requirement. Refresh readings once per selected control sample and clear history across row/episode changes. | TST-378/379: deduplication, lifecycle/real service, import boundary, snapshot serialization and manual browser review. |

All new runtime checks are **Pending user execution** (TST-376–379).
The user's report that the earlier viewer runs successfully is scoped to its
basic operation; it does not establish this later common panel's acceptance.

### Reuse sources and adaptations

The adjacent mjlab checkout is recorded in
`references/flight-panel-mjlab-source-2026-12-13.txt` with hashes in the matching
SHA-256 manifest. Reuse `viewer/viser/term_plotter.py` unchanged for flight
history. `viewer/viser/overlays.py` supplies tab construction, selected-row
history reset and cleanup patterns. `viewer/viser/reward_bar_panel.py` supplies
the HTML-panel precedent; standard-library HTML escaping protects model/channel
names and units. The native `flight_panel.py` coordinates those components;
`flight_telemetry.py` is necessary to adapt their manager-driven readings to
native physical state without evaluating task terms. BaseViewer and playback
widgets remain shared. Top/Side/Orbit presets use the existing camera settings.

The backend's public `read_state`, `read_mass_sample`, `sample_environment`,
quaternion helpers and state/control layouts supply the readings. Environment
and mass readers perform pure batched device-side work; only selected-row
results reach the host. Reads are cached between control samples, but this
diagnostic feature adds readback work to interactive playback. No throughput
claim is made, and training/headless play do not activate the panel.

`EntityCfg.telemetry_channels` / `get_telemetry_channels(runtime)` declare
physical presentation metadata. Each FlightTelemetryChannelCfg identifies a
named subsystem field, optional indices, unit, label, group and affine unit
conversion. The shared piston profile binds absolute rotor speed and tank
contents/held tank fuel flow using the model's tank count and fuel layout.
There is no viewer branch for a particular aircraft. Other models declare
their own channels. Unexported thrust, power, battery, actual surfaces,
acceleration, load factor, net wrench and contact feedback remain N/A; commands
are never used as fabricated measurements. This change introduces no backend
force/FCS recomputation or inferred stall/safety envelope.

The action term exposes read-only-by-contract processed/clipped diagnostics.
Clipping indicates an affine request changed by a bound; scaling alone is not
clipping. Manager input is after any VecEnv wrapper clipping, so it is not
claimed to be the original pre-wrapper actor output. At reset, previous-episode
action rows are unavailable; current held/default model inputs are separate.
MSL/AGL use the configured physical environment origin/terrain. The visual
grid is never used as a terrain sensor. Session JSON adds the selected physical
snapshot; task evaluation reports and physics/model identity remain unchanged.

### Notices and license records

TST-380 is **Pending user manual review**: LICENSE.jsblab adds jsblab identity,
the 2026 contributor/modification notice and third-party boundaries while
retaining the original Apache text and mjlab notice. NOTICE.jsblab records
both source attributions, native backend/viewer/panel adaptations, source
references and the separate Isaac Lab/JSBSim asset notices. Original file
headers and LICENSE.isaaclab remain intact. Static source/text inspections
are recorded separately; no legal-compliance or runtime pass is inferred.

### User-run panel verification

Use the existing `bash tests/integration/verify_flight_viewer.sh`. It now adds
`test_flight_panel.py` for telemetry purity/semantics, metadata, controls and
history lifecycle; the real viewer service check also exercises the reused
plotter and common-panel snapshot. CPU only, no training, approximately 1–5
minutes after dependencies download and up to 4 GiB RAM. Evidence stays under
`outputs/flight-viewer/cpu.<suffix>/`. Manual browser checks and panel meanings
are in [the viewer guide](../docs/flight-viewer.md). The assistant executes no
tests, viewer, policy rollout or training.

CHG-072; SCP-008/012/013/014/022/023, ENV-001, RL-006/009,
VIS-001–004, TST-372–375. Status: **Pending user execution**.

## Requirements

| ID | Requirement | Acceptance |
| --- | --- | --- |
| VIS-001 | Reuse mjlab's applicable viewer lifecycle and Viser playback controls. Add optional `play --viewer viser`; retain default `--viewer none` bounded headless evaluation. Support checkpoint, exported, zero and random policy selection through the existing task registry and loader. | TST-373/374/375: shared scheduler and callbacks, CLI routing, real server/native steps, manual policy playback. No MuJoCo physics or rendering import in the native viewer path. |
| VIS-002 | Display a generic FRD aircraft glyph, transformed consistently from native NED state to ENU. Flight model selection must remain data/registry driven; graphics must not affect forces, contacts, sensing or model identity. | TST-372: known headings/pitch and nontrivial quaternion composition; TST-374/375: real scene and browser orientation. Aircraft scale is configurable through the task's ViewerConfig. |
| VIS-003 | Read selected owned state rows before host transfer. Show one selected environment with a bounded trajectory, deduplicated between control steps. Never join trajectories across environment switches or automatic/manual episode resets. | TST-372: ordered owned backend snapshots, invalid selection, selected-row scene readback, bounded history, reset/row discontinuities. TST-374/375: real reset and environment switch. |
| VIS-004 | Support pause/play, one control-step advance while paused, reset, upstream speed multipliers, follow/free camera, camera reset, trajectory clear, and graceful cleanup. GUI callbacks enqueue actions for the main loop. Report faults and pause; do not hide them as successful evaluation. Keep simulation/control/render clocks separate. | TST-373: scheduling, queueing, faults, camera follow and server ownership. TST-374/375: real service, browser controls, cleanup and preserved headless reports. |

## Reuse and minimal adaptations

Reference the adjacent `../mjlab/src/mjlab/` files below; the exact checkout and
file hashes are recorded in `references/flight-viewer-mjlab-source-2026-12-13.txt`
and its companion SHA-256 manifest. Copied Apache headers and package notices
are retained.

- `viewer/base.py`: reuse the existing copied BaseViewer without replacing its
  sim-time budget accumulator, action queue, speed controls, single stepping,
  policy reset hooks, SIGINT handling or render timing.
- `viewer/viser/viewer.py`: extract its Simulation folder into shared
  `viewer/viser_controls.py`, used by both the retained MuJoCo Viser viewer and
  the native flight viewer. Keep the callback-to-action-queue behavior. Reuse
  camera-control configuration and follow intent; native flight implements
  translation of the user's camera offset around one selected aircraft target,
  replacing the articulated-body scene lookup.
- `viewer/viewer_config.py`: reuse camera distance/azimuth/elevation, origin
  type and environment index. Add flight glyph scale and bounded trail size.
  `ManagerBasedRlEnvCfg.viewer` exposes this configuration just as mjlab does.
- `viewer/viser/scene.py`: MuJoCo geometry/readback cannot consume native
  FlightState. The native scene replaces this binding with Viser frames,
  boxes, a navigation grid and line segments, using the backend's public
  quaternion math. No custom WebGL/frontend, mesh loader or physics engine.
- `scripts/play.py`: retain task-first parsing and existing policy selection.
  The native backend supports `none` and `viser`; upstream `native`/`auto`
  selection would imply a MuJoCo display binding and is not offered here.

The browser starts **paused**, allowing a connection before a short bounded
flight advances. It uses the upstream server's printed URL and stops on Ctrl+C
or the configured step limit since the latest manual reset. Closing a browser
tab does not stop the process. Only the selected row's pose is transferred to
the host. Trajectory storage is bounded (default 2000 points).

Positions use metres: `(east, north, up) = (NED.y, NED.x, -NED.z)`. The display
quaternion is `q_NED_to_ENU * q_body_to_NED` in Hamilton wxyz order; the glyph's
local axes remain FRD. Positive pitch lifts the nose. The grid is the local
navigation-origin plane, **not terrain or an MSL-height model**. Physics still
owns the original state, contacts, dt and control decimation.

CHG-075 explicitly expands the fixed reference quaternion to each input batch
shape before calling backend multiplication. TST-372 covers scalar, singleton,
multi-row and nested batches in float32/float64; the first user run's rank
mismatch is preserved in [the failure/correction record](test-results/2026-12-13-flight-viewer-first-run.md).
Corrected runtime acceptance is Pending user execution.

The CHG-072 initial version shows native control-step poses directly. Display refresh
does not introduce policy calls or physics substeps; pose interpolation is
deferred. At the current C172 task's 5 Hz control rate, aircraft motion is
therefore stepped. CHG-073 adds common panels and flight-state history above.
Checkpoint hot switching, external meshes,
video capture, terrain graphics and sensor simulation are subsequent scope.
The reusable upstream implementations remain available as port references.

## Dependencies and report contracts

Viser is an optional `jsblab[viewer]` extra, without an exact installation pin.
Its transitive packages are resolved by uv; the lock records the chosen
versions, separately from compatibility requirements. No direct trimesh,
mjviser, MuJoCo or Warp requirement is added. Headless entry points do not
import Viser. The lock update resolves metadata only; it is not a viewer test.

Headless `play` retains its existing evaluation metrics/report schema. An
interactive session can reset and change the selected environment, so its
optional `--output` is explicitly a `jsblab-viewer/v1` session report with
actual total steps, steps since reset and last error, not a matched policy
acceptance report. Use `--viewer none` for baseline comparisons. The scene is
external to `render_mode`; this feature does not implement sensor rendering.

## User-run verification

Run from the repository root:

```sh
bash tests/integration/verify_flight_viewer.sh
```

This installs/synchronizes the optional extra through uv, runs backend
simulation regression (including selected-state snapshots), viewer unit tests,
a real loopback Viser server with two native control steps, and a two-step
headless zero-policy rollout. It does not train or load a trained checkpoint.
Allow approximately 1–5 minutes after downloads, up to 4 GiB RAM, no GPU.
The service test uses an ephemeral loopback port and closes the service in
cleanup. Results, logs, package versions, source manifests and the headless
report go to `outputs/flight-viewer/cpu.<suffix>/`; failures propagate.
Status: **Pending user execution**, TST-372–374.

The backend now contains one additional simulation test (246 total methods
in the generic suite). Existing Milestone 1/aircraft regression wrappers update
their backend count guards accordingly; historical 245-method evidence is
unchanged. These full-suite wrappers are not executed by this change.

For manual browser acceptance, see [the viewer usage guide](../docs/flight-viewer.md).
TST-375 is **Pending user execution**: verify aircraft orientation, trajectory,
camera follow/orbit, pause/single-step/speed/reset, environment switching,
and checkpoint/export playback. Record the printed service URL, device,
policy/run identity, environment count, seed, observations and session report.
Manual browser inspection is separate from the automated API smoke test.

## Aircraft resource descriptors and static visual meshes (CHG-085)

| ID | Requirement | Acceptance |
| --- | --- | --- |
| VIS-013 | Register a single aircraft resource XML that references JSBSim dynamics and an optional static visual mesh by relative paths. Describe local pose, scale, and excluded source nodes. Expose resolved resources for independent simulation/rendering consumers. | TST-398: C172P/C172R registration, alternate raw asset roots, relative resolution and path boundaries. |
| VIS-014 | Render the visual through Viser using its public GLB scene node. Use packaged Assimp Python bindings for source-format import and trimesh for in-memory GLB, preserving triangle geometry, local transforms, diffuse textures and opacity. Apply the declared mesh transform at the current physical CG and reuse the scene node over flight steps. | TST-398: direct GLB bytes, actual C172P AC3D conversion, embedded images, selected-CG offset, one-time loading, real Viser node and existing playback checks. |

The catalog points to `aircraft/<id>/model.xml`. The `jsbsim` element
references the existing dynamics XML. An optional `visual/origin` declares
XYZ in metres at the fixed FRD datum and RPY in radians mapping mesh-local
axes into FRD. The `visual/geometry/mesh` element declares a relative
`file`, positive scalar `scale`, and optional named node exclusions.
The backend resolves its usual propulsion dependencies from the referenced
airframe. External raw JSBSim roots can reuse the packaged descriptor's
relative paths. The model identity continues to use the backend's physical
source records.

The layout follows the local ProjectAirSim Python example
`client/python/example_user_scripts/jsbsim/cessna_310/sim_config/robot_c310_jsbsim.jsonc`
and `projectairsim/src/projectairsim/schema/robot_config_schema.jsonc`.
Those use JSON robot configuration with JSBSim root, named model, and
link visual geometry/origin. The native `core_sim/src/link/geometry/file_mesh.cpp`
reads file names and scale, with Assimp rendering in
`unreal/Blocks/Plugins/ProjectAirSim/Source/ProjectAirSim/Private/Renderers/AssimpToProcMesh.cpp`.
The jsblab XML records equivalent resource and transform inputs for a future
cross-simulator renderer. The local mjlab references
`src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py` and
`src/mjlab/viewer/viser/scene.py` select model data and instantiate visual
geometry once. The flight scene reuses its current entity/scene and pose
lifecycle with the aircraft's resolved resource descriptor.

C172P uses the copied FlightGear AC3D source at commit
`66ae50bd092ab2487caea3f53fbee7640920cdb9`. The source has aft/up/left
mesh axes. The configured rotation maps these into FRD. Its origin is
provisionally aligned to the JSBSim visual reference point, pending browser
review of the registration. The initial visual is a static configuration
with source node exclusions for the fast propeller and parked equipment.
FlightGear property animations and aircraft-specific material effects
require later work. The converter handles static triangular geometry with
external diffuse textures. GLB is accepted directly and ordinary glTF can
be repackaged through trimesh. The `viewer` extra supplies
`assimp-py>=1.1.0`, trimesh and Pillow. The lock resolves Assimp bindings
1.1.0 on Python 3.10/3.11 and 1.2.0 on Python 3.12 and above.

The user-run CPU command below covers the descriptor, GLB and actual AC
conversion, source node use, selected CG and scene updates, followed by the
existing Viser regression. Allow approximately 1–5 minutes after dependency
downloads, 2–4 GiB RAM, and a few tens of MiB for additional wheels. No training
or checkpoint is required. Logs and source records are under
`outputs/flight-viewer/cpu.*/`.

```sh
bash tests/integration/verify_flight_viewer.sh
```

For visual alignment use the existing browser command in
[flight-viewer.md](../docs/flight-viewer.md). Confirm the nose points west
at the initial heading, the wings are horizontal and the mesh tracks the
selected environment in each scene mode. TST-398 Passed at `23ddd20` (CHG-089).
The future ProjectAirSim integration can use the same descriptor paths and
raw source mesh with its Assimp rendering path.

## Aircraft-independent descriptor selection (CHG-086)

| ID | Requirement | Acceptance |
| --- | --- | --- |
| VIS-015 | Select registered aircraft resources through a shared entity configuration independently of aircraft identity and propulsion profile. Playback of registered tasks shall use the existing play command, visual conversion and pose lifecycle for all selected descriptors. | TST-399: register a glider in a fixture catalog, select it by ID, read its JSBSim XML, convert its OBJ geometry through the same Viser scene, and verify that the piston profile inherits resource selection. |

The common `AircraftEntityCfg` inherits the existing entity lifecycle and
resolves the aircraft descriptor for any supplied native runtime. Physics
profiles inherit the resource selection and build the corresponding supported
native simulation. The existing piston profile delegates dynamics loading to
that shared descriptor. The separation follows the adjacent mjlab
`src/mjlab/entity/entity.py` `EntityCfg.spec_fn` model selection convention,
with a flight resource descriptor and the JSBSim runtime factory as the
backend-specific inputs. The task configuration selects a registered aircraft
ID, and the descriptor's relative resource paths remain bounded by the asset
root. The existing playback command and registration mechanism are retained.

New models require a descriptor and compatible source geometry for visualization.
Training or advancing a particular aircraft requires a compatible native physics
profile. The existing visual conversion covers static geometry and the source
material subset of VIS-014. Aircraft-specific motion and material effects
remain future work.

TST-399 is included in the same `verify_flight_viewer.sh` CPU verification,
with the resource and evidence budget specified under CHG-085. The glider
fixture uses the bundled SGS dynamics XML and temporary OBJ geometry. The
C172P developer Blender file has been removed from the asset copy at the
user's request. Its original upstream source remains available. TST-399
Passed at `23ddd20` (CHG-089).

## Parallel aircraft display (CHG-093)

VIS-016 extends VIS-003. Render the selected aircraft and up to
`ViewerConfig.max_extra_envs` peers (default two) in Viser. Keep the selected
row's telemetry, history, trajectory and follow camera independent of peer
visibility. The display must never modify native state, observations or rewards.
Attitude uses labeled, fixed comparison slots with configurable spacing.
Trajectory uses unmodified physical ENU positions, including overlaps.

The copied `viewer/viser/scene.py` and `viewer/offscreen_renderer.py` follow
`thirdparty/mjlab/src/mjlab/`. The corresponding adjacent `../mjlab/src/mjlab/`
sources were also reviewed. Retain selected-only slicing, batched handle updates
and the configured extra environment limit. VIS-017 supersedes the original
primary-first ordering because native flight origins coincide.
Use Viser's batched GLB for multiple static instances, composing each FRD
visual origin, CG and rotation before transfer. Supply missing UVs for
untextured Assimp parts because Viser 1.1.1 merges primitives for instancing.
The single aircraft path retains its frame and GLB. Aircraft without visual
assets use the existing glyph in each visible slot.

TST-405 and TST-406 run together via `bash tests/integration/verify_flight_viewer.sh`.
Allow roughly 1–5 minutes and 2–4 GiB RAM on CPU with dependencies installed.
Logs, environment inventory and source manifests go to
`outputs/flight-viewer/cpu.*/`. No PPO training is involved. For TST-407,
run the four-aircraft command in the README, open Viser and check the
labels, independent attitudes, selected-only control, row selection, actual
trajectory and new start states on reset. Allow another 2–5 minutes with a
WebGL browser. The manual preview writes no report by default.

## Stable environment selection (CHG-094)

VIS-017 follows the persistent environment IDs in
`../mjlab/src/mjlab/viewer/viser/scene.py` and the copied `viewer/viser/scene.py`.
Keep the batched GLB and glyph order independent of the inspected row. In
Attitude, assign slot `env_idx % capacity` and replace only its occupant when
selecting an unseen environment. Single selection still uses the centered slot.
Emphasize the selected label and retain camera position and target on selection.
In Trajectory, resume following from the new position without applying the
distance between two aircraft as camera motion. Bind telemetry and the new
trail to the selected row and its own episode counter.

TST-408 uses the same CPU script and resources as TST-405. For the manual
check, pause the four-aircraft preview, orbit and zoom, then switch from
Env 0 to Env 3 and back. Verify stable airplane and label locations, changed
selection emphasis and the current environment in Playback. Repeat in Trajectory and check that
the camera stays still on selection and follows subsequent movement.

## Playback-only viewer (CHG-095)

VIS-018 supersedes earlier requirements to mount data tabs and independent plots
in the active viewer. The main 3D scene and right-hand Playback tab retain
status, faults, timing, simulation controls, environment selection and cameras.
Keep the optional in-scene Trajectory mode and its selected-row trail. Do not
create the Flight, Controls, Systems or History tabs or either spatial chart.

As in `../mjlab/src/mjlab/viewer/viser/viewer.py`, keep simulation controls
separate from overlay setup. Use the copied playback controls and BaseViewer
lifecycle. Leave the flight panel and plotting components available for
standalone use. Read selected-row telemetry when building the session summary
so `jsblab-viewer/v1` retains its `flight` snapshot without per-frame panel work.

TST-409 uses the CPU command and resource budget for TST-405. Check the
playback-only layout and exercise panel components separately. For manual
review, restart the README preview and check the full-width scene, single
Playback tab, environment selection, pause, step and in-scene trail.

## Online signal analysis (CHG-096)

| ID | Requirement | Acceptance |
| --- | --- | --- |
| VIS-019 | Provide task-independent selected-environment signals on the existing play clock. Use English names, units, aircraft capabilities, cached observations, targets and completed transition values. Preserve unavailable samples as gaps, bound history and separate episodes. | TST-410/411 |
| VIS-020 | Offer 3D, live analysis and split views over the same Viser session. Support searchable signals, drag and drop, unit-aware overlays, synchronized cursors, zoom, pan and live follow. Keep VIS-018's Playback layout. Serve only live memory and stop with the viewer. | TST-411/412 |

### Sources and design

Use the copied mjlab BaseViewer, Viser controls and native flight telemetry.
The applicable sources in `../mjlab/src/mjlab/viewer/viser/` and
`thirdparty/mjlab/src/mjlab/viewer/viser/` are `viewer.py`, `overlays.py`
and `term_plotter.py`. The manager iteration, selected environment,
bounded histories, reset on context change and paused-step handling inform
`packages/jsblab/src/jsblab/analysis/signals.py`. Keep the copied license
and attribution. Read observations from the committed buffer so display
cannot sample noise again. Keep raw weighted reward rates distinct from
the potentially time-scaled total. Optional per-component labels live in
`ViewerConfig.signal_names`. Keep task and aircraft identifiers out of the
analysis module. Use only the selected row of observation and target terms
up to 128 components, leaving large feature maps on the original device.

### Main page integration (CHG-097)

VIS-021 requires the English **Viser 3D**, **Live Analysis** and **Split**
views on the existing Viser page. Keep the 3D client mounted, preserve the
chart layout, and let each browser resize the split with a draggable divider.
TST-411/413 cover this change. This supersedes CHG-096's extra HTTP port.

Follow `../mjlab/src/mjlab/viewer/viser/viewer.py` and use public
`gui.add_html` handles. The installed Viser 1.1.1 client renders the supplied
HTML in `client/src/components/Html.tsx`. Embed only packaged code in a
same-origin srcdoc frame. Use a manual HTML popover to avoid clipping inside
the control dock, keeping the controls and canvas in their original DOM.
The browser needs support for popovers and CSS :has(). Reuse the jsblab
prototype's SVG and browser interactions for synchronized charts. Separate
escaped JSON updates travel over the existing Viser connection. Bounded
sample blocks allow late clients to recover the current window even when
Viser coalesces intermediate GUI updates. No additional runtime dependency,
frontend build or second simulation is needed.
Only the viewer thread reads the environment. Capture the initial state and
each new control step, including multiple steps per rendered frame. Clear
the time series when switching environments. Keep the layout and mark
episode boundaries within the same window as specified in VIS-027.
The live workspace has no recording, file input, playback or export.
Headless execution and the final session summary keep their existing contracts.

### User-run acceptance

Run `bash tests/integration/verify_flight_viewer.sh` for TST-410/411/413.
Allow 1–5 minutes of CPU time and up to 4 GiB RAM after dependency downloads.
The script uses a loopback Viser port and saves logs, installed versions,
source hashes and status under `outputs/flight-viewer/cpu.<suffix>/`.

For TST-412/413 use a WebGL browser and the command below. Budget 2–5 minutes
and up to 4 GiB RAM. Record browser observations alongside the CPU logs.
The preview writes no signals to disk.

```sh
uv run --locked --package jsblab --extra viewer play Jsblab-Heading-Random-C172P \
  --agent zero --viewer viser --device cpu --num-envs 4 --max-extra-envs 3 \
  --steps 299 --seed 100
```

1. Open the Viser URL. Step while paused. Confirm
   one sample per step and no new points while paused.
2. Play in split view. Check the moving aircraft, simulation time and
   English names and units. Overlay the ground track target and feedback. Add
   True airspeed and confirm a separate chart. Test search, removal,
   linked cursor, zoom, pan and follow.
3. Switch views without restarting play. Switch environments and reset.
   Verify the selected environment starts a fresh series. Resetting the
   same environment preserves the window, breaks traces at the marker
   and retains chart selection without a stale reward value.
4. Verify English controls and hints in all views. Drag the divider in both
   directions. Confirm the 3D canvas and plots resize without clipping or
   restarting. Switch away and back to check the width. Try arrow keys and
   double-click to restore equal widths. Confirm one Viser origin and no
   analysis HTTP polling. Open a second browser tab mid-flight to check
   history and independent layouts. End play with Ctrl+C and check that the
   viewer shows disconnection or **Waiting for Viser**.

### Fixed workspace header (CHG-098)

VIS-022 keeps the full-width jsblab navigation bar at the same position in
every view. The divider belongs to the workspace below it. Clip the embedded
overlay around the 3D pane so the existing Viser controls receive input.
Resize charts when their pane changes width, including during a paused step.

For TST-414, repeat the TST-412 browser preview above at a fixed window size.
Cycle through all three views and drag the divider both ways. Check that
the bar spans the window, its buttons stay in place and the divider starts
below it. Verify camera orbit, Playback controls, chart resizing while paused,
keyboard adjustment and double-click reset. Repeat after resizing the window.

### Task comparisons (CHG-099)

VIS-023 lets tasks pair existing target and feedback signals and optionally
reference an error. Preserve the single signal catalog, original groups and
manager reads used by VIS-019. The copied mjlab term plotter and overlays
provide selected-row histories but lack task-specific physical relationships.
Declare these in ViewerConfig and resolve exact group/name paths to existing
column indices only when the schema changes. Require equal unit labels.
Use the task's signed error, including wrapped track error. Keep user edits
when new terms appear. Fall back to the general layout without valid pairs.

TST-415 uses the TST-410 CPU command and resource budget above. Repeat the
TST-412 preview. Check altitude in feet and ground track in degrees, dashed
targets, solid feedback, and cursor errors. Search for Target ground track and
check that Ground track and Ground track error are returned once in their original
groups. Remove a chart, change environment and restore the task charts with
Reset layout.

### Target reference frames (CHG-100)

VIS-024 requires target labels to identify the physical quantity, reference
and direction where relevant. Keep those meanings in the task configuration
and retain the existing mjlab-derived term selector and unit metadata.
Allow long labels to wrap in the signal list and chart legends. Preserve
command values, observation order, reference frames and comparison bindings.

For TST-416, use the TST-410 CPU command and TST-412 browser preview above.
Inspect RL Targets and the chart legends in both Live Analysis and a narrow
Split view. Check the local NED altitude reference in feet and the clockwise
ground track reference in degrees. Search for each target and confirm the
feedback and signed error remain associated.

### RL signal group labels (CHG-101)

VIS-025 displays RL Targets and RL Observations in the signal list, search
and tooltips. Preserve signal names, group keys and chart bindings.
For TST-417, use the TST-412 preview. Search for each prefixed group and
inspect the signal and legend tooltips. Confirm unchanged comparison charts.

### RL signal sources (CHG-102)

VIS-026 extends the RL prefix to Actions, Processed actions, Clipping,
Reward, Reward rates and Metrics. Preserve simulator labels and internal
keys. For TST-418, step the TST-412 preview and search for `RL` alone.
Confirm only available RL groups appear, including transition values.
Clear the search and verify Commands, Actuators and flight state retain
their original labels. Check the chart tooltips and paired signal search.

## Continuous play and live history (CHG-103)

ENV-019 and VIS-027 extend the copied mjlab train/play registration and
viewer lifecycle. The reference paths under `../mjlab/src/mjlab/` are
`scripts/play.py`, `viewer/base.py`, `envs/manager_based_rl_env.py`,
`envs/mdp/terminations.py` and `tasks/velocity/config/g1/env_cfgs.py`.
See also `thirdparty/mjlab/src/mjlab/scripts/play.py`. The G1 play example
uses a very long finite episode. Continuous flight uses an explicit absent
horizon so no time threshold can trigger a reset.

- ENV-019 preserves finite training and rejects an absent training horizon.
  The four basic-control tasks train for up to 299 control steps per episode.
  Play defaults to no episode limit. A positive finite `--episode-length-s`
  enables one. The shared timeout mask is false when the limit is absent.
  Only the rsl-rl adapter supplies an integer maximum for its public contract.
  Unbounded reward logs use elapsed duration per row, with a one-step minimum.
  Task and fault handling remain independent of the horizon. Viser uses the
  copied open-ended loop unless `--steps` is provided. Headless evaluation
  defaults to 299 steps. Milestone 2 comparisons specify 59.8 s explicitly.
- VIS-027 uses a fixed-capacity deque and a viewer-relative simulation
  clock. History advances across automatic and manual resets of the same
  row. Break traces and mark the boundary. Evict old markers with samples.
  Start a fresh series on row changes. Deduplicate paused frames. Preserve
  the existing one-port feed, bounded late-client replay and chart controls.
  This supersedes the earlier VIS-019 reset clearing behavior for signals.
  Three-dimensional trails remain episode-local.

TST-419/420 use `bash tests/integration/verify_flight_viewer.sh`. With a
cached environment allow 1–5 minutes on CPU and up to 4 GiB RAM. Evidence
is under `outputs/flight-viewer/cpu.<suffix>/`. For the browser review,
allow a further 2–6 minutes on CPU and up to 4 GiB RAM.

```bash
mkdir -p outputs/flight-viewer
uv run --locked --package jsblab --extra viewer play Jsblab-Heading-Trim-C172P \
  --agent zero --viewer viser --device cpu --num-envs 4 --max-extra-envs 3 \
  --seed 100 --steps 340 --output outputs/flight-viewer/continuous.json
```

Click **Play**. Check the episode does not end solely at step 299. After
300 samples the window stays full as the oldest sample leaves. Observe
increasing sample IDs and time. Repeat with `--episode-length-s 20` and
a separate output path. Check markers, disconnected lines, manual reset
while paused, and a fresh series after changing the selected environment.
An altitude excursion or fault is an independent event.

## Viewer timing (CHG-104)

VIS-028 preserves the copied `viewer/base.py` budget and speed controls.
Restart the short rate window on resume to exclude paused time. Instrument
the existing synchronous flight loop with standard-library host clocks.
Expose cumulative mean milliseconds per completed batch in Timing and JSON.
Avoid device synchronization, changes to the solver or a second simulation.

TST-421 uses the CPU script above and the [comparison procedure](../docs/flight-viewer.md#diagnosing-actual-rt).
Hold the policy, seed, batch and target speed constant. Record both sets of
host times, observe Actual RT after warm-up and check pause/resume. Distinguish
the control budget, host component costs and browser frame rate. On CUDA
asynchronous work can be attributed to a subsequent readback. Do not infer a
component bottleneck from the aggregate rate alone.

## Physics Breakdown (CHG-108)

VIS-029 extends Timing with an optional, bounded, batch-wide capture.
The original VIS-028 host timers remain asynchronous. Only explicit CUDA
captures wait on a final stream event per measured step. See the
[profiling contract](31-physics-profiling.md) for PRF-001/002, the mjlab
source mapping, timing semantics, TST-428–432 and CPU evidence.
