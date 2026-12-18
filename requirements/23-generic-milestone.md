# Generic foundation and C172 demonstration milestones

SCP-021 and DEC-028 establish the delivery order confirmed by the user.
TST-229 reviews the boundaries and acceptance evidence. Implementation progress
and observed test results are tracked in the [implementation ledger](implementation-status.md).

## Milestone 1 — Generic foundation

| Area | Exit criteria | Acceptance |
| --- | --- | --- |
| Standalone `jsbsim_torch` | Assemble a declared generic model with named inputs and explicit SI state. Advance parallel rows on CPU and CUDA. Support selective reset, independent random streams, fault containment, and supported checkpoints. Run the same library independently of `jsblab` and rsl-rl. | TST-109, TST-301–338 applicable backend subsets. |
| Backend numerical and performance evidence | Record each supported subset and its constraints. Retain reference attribution, perform the shared constant-mass native regression on the current sources, and record a generic throughput baseline with the declared workload. | TST-310, TST-313/334, VAL-001/002/004/011. |
| Generic `jsblab` task infrastructure | Compose named policy inputs, observation groups, rewards, episode endings, and independently randomized resets over any compatible configured simulator. Provide reusable task lifecycle and observation processing for parallel sampling. | TST-103, TST-339–344, ENV-001–011. |
| Reusable rsl-rl boundary | Preserve transition snapshots through rollout storage, distinguish time limits from terminal outcomes, and support correct final-observation value targets for truncated trajectories. Exercise the public runner with a small synthetic update. | TST-340/345/346, within the generic subsets of TST-103/105. |

Use a synthetic model with known expected behavior for the cross-package
checks. Data for a specific aircraft, learning-quality thresholds, and complete
JSBSim compatibility are outside the first milestone's acceptance. Name any
additional reusable module by the missing requirement it serves. Prepare
execution instructions and use user-provided verification evidence.

## Milestone 2 — C172 training and inference

Integrate the C172P model from the recorded JSBSim baseline and build the first
heading and altitude task using the [JSBGym reference contract](12-first-aircraft-and-tasks.md).
Confirm the aircraft's actual model and task dependencies and verify both before
interpreting training results. Train a policy using rsl-rl PPO, save its
checkpoint and configuration, and demonstrate standalone inference and one
policy export with equivalent actions. Record the evaluation conditions and
tracking results. TST-102/105/106/111/112 and VAL-002/005/006 govern this
milestone. The C172 configuration and policy stay in the aircraft/task
integration layer.

### Aircraft examples validate shared capabilities

SCP-022 applies throughout development of every aircraft example. Use the
example to find and verify missing reusable behavior. For example, a new
propulsion requirement can justify a configurable engine component.
Aircraft parameters, chosen control channels, reset conditions, and task
targets belong in assets, catalog records, or task configuration. Record
the general capability and its verification when extending the framework.
Use the common registry and XML loader to select the example model.

### Aircraft asset ownership

`jsblab.asset_zoo` owns aircraft selection and the model configuration used
by tasks, alongside its copy of the physical XML and referenced files. The
C172P catalog uses `asset_zoo/aircraft/c172p/c172p.xml` and the shared
`asset_zoo/engine/` directory for the engine and propeller files. Preserve
the JSBSim v1.3.3 source paths and licensing in the asset records.

The task selects the aircraft in jsblab and passes the XML entry point and
asset root to the `jsbsim_torch.models` import interface.
`jsbsim_torch` owns parsing, physical validation, model assembly, and
batched execution. Standalone backend users can use the matching XML snapshot
under `jsbsim_torch/assets` or supply their own asset roots.

This follows the local mjlab checkout at
`447b0edb93844cc6ea25ff1a0aab8dd8ee173730`. Its
`src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py` resolves
`xmls/g1.xml` and defines the robot configuration that
`src/mjlab/tasks/velocity/config/g1/env_cfgs.py` selects. The generic
importer in jsbsim_torch performs the corresponding model construction.
TST-230 reviews the asset boundary. TST-112 covers the real C172P files and
their baseline dependencies.

### Bundled JSBSim XML snapshot

Both packaged asset roots were initially populated from the same upstream XML
snapshot from JSBSim `v1.3.3` at
`66f7fafc07fe13e7ede9db20873030fed2881713`. The files were extracted from
the tagged Git tree.

| Upstream directory | XML files per copy |
| --- | ---: |
| `aircraft/` | 223 |
| `engine/` | 92 |
| `systems/` | 30 |

The aircraft tree includes 59 model and fixture subdirectories and the
upstream aircraft template. The `aircraft/mk82/` standalone ordnance
directory is outside the aircraft snapshot. The `aircraft/LM/` directory
contains only an installation note at this tag. Directory layout,
filename case, and XML contents retain their upstream form.

Each root includes the upstream authors, copying notice, and accompanying
model notes. CHG-049 originally added project-owned JSBSim-SHA256SUMS files;
TST-349 preserves that historical inventory/byte-check evidence. CHG-083 removes
both fixed manifests and mandatory catalog byte/dependency-set comparison at
the user's request. Valid local XML edits do not need checksum regeneration or
an exact match to the initial upstream snapshot. The two asset roots are
independent copies, and model import/flight behavior is verified per supported
model. Attribution and baseline provenance remain recorded.
[JSBSim v1.3.3 source](https://github.com/JSBSim-Team/jsbsim/tree/v1.3.3).

### XML source loading

`jsbsim_torch.models.load_aircraft_xml(path, asset_root=...)` reads an
`fdm_config` document with the standard-library XML reader. The result
preserves the parsed airframe, including mounting and fuel-feed declarations,
and maps each propulsion reference element to its parsed source document.
Each file records its SHA-256 digest. Multiple references to one file share
the same parsed source. The loader resolves `<engine file="...">` and its
`<thruster file="...">` using the aircraft-specific engine directories
before the asset root's `engine/` directory. Other external XML includes
raise an unsupported-model error. Lookup mirrors the engine-loading branch
of `FGPropulsion::FindFullPathName` and `FGModelLoader::Open` at the fixed
JSBSim baseline, within the caller's supplied asset root.

`jsblab.asset_zoo.load_aircraft(model_id, asset_root=...)` loads a record
from `aircraft_catalog.json`. Each record specifies the airframe XML entry;
supported engine/thruster dependencies resolve from the current XML through the
backend reader. No fixed hash manifest or baseline dependency list is consulted.
The default root is jsblab's editable asset directory. An explicit root can
supply edited assets, including supported aircraft-local references. C172P and C172R use this shared
entry. Their registration covers XML source loading. The existing
`load_c172p_xml(asset_root)` package entry forwards to the catalog.

Current file digests remain provenance/model-identity metadata. Existing
checkpoint/export model-ID checks are separate and unchanged: editing model
bytes can change the ID and cause an old policy to be rejected. XML validity,
file resolution and supported-model requirements remain in force. TST-395
covers editable loading and reference changes; TST-396 reviews documentation.
Changed-source acceptance is Pending user execution.

The
aircraft-specific header describes the asset as educational and specifies
that the model is not for sale. Retain the asset's own provenance and
distribution terms when preparing packaged resources.
[JSBSim v1.3.3 C172P source](https://github.com/JSBSim-Team/jsbsim/blob/v1.3.3/aircraft/c172p/c172p.xml).

TST-347 covers six tests for reference search order, repeated use, missing or
invalid files, unsupported includes, and the C172P digests. TST-350 adds
three tests for shared catalog loading, unknown model IDs, and verification
of the resolved file set. From the repo root, with the locked uv environment
and the matching local JSBSim files used by the external-root tests, run the
following. It runs 19 methods covering XML loading, SI conversion, and
fixed-pitch propeller loads. Allow about 5–20 seconds on CPU and up to 1 GiB
RAM. The command writes `outputs/aircraft-catalog-cpu.log`.

```sh
(
  set -eo pipefail
  mkdir -p outputs
  uv run --locked --no-sync --package jsblab tests/integration/test_aircraft_xml.py -v \
    2>&1 | tee outputs/aircraft-catalog-cpu.log
)
```

The source-loading check prepares the input for SI conversion and physical
assembly. The existing JSON assembly entry serves generic JSON models.

### SI geometry, mass, and fuel

`jsbsim_torch.models.read_aircraft_parameters()` converts the parsed
aircraft's `metrics`, `mass_balance`, and fixed liquid tanks into SI
parameters. It uses the existing unit converter. A location in JSBSim
structural coordinates is rotated about the fixed datum by 180 degrees
around Y, giving `(-x, y, -z)` in body FRD. Dry CG, named reference
points, mass offsets, and tank locations share this datum. Force and inertia
calculations can shift from this datum to the instantaneous center of gravity.

The dry configuration combines empty-aircraft mass and inertia with XML point
loads using `MassProperties.from_components`. It applies the actual JSBSim
XML `negated_crossproduct_inertia` convention when placing the off-diagonal
matrix entries. The fuel helper returns the existing `FuelTankBank` and an
owned initial contents tensor. The supported tank subset is fixed liquid
fuel with zero unusable mass. Optional radius and inertia factor give an
isotropic specific inertia of `0.4 * inertia_factor * radius²`. The C172P
XML omits tank radius and uses point reservoirs. Point-mass shapes, different
drain locations, and other unsupported mass and tank options raise explicitly.
The engine's fuel demand and routing are separate powered assembly work.

At the pinned baseline the wing area is 174 ft², the empty aircraft and pilot
weigh 1500 lb and 180 lb, and both 185 lb tanks start with 100 lb of fuel.
The corresponding dry and gross masses are 762.0351816 kg and 852.7536556 kg.
The source semantics come from `src/models/FGAircraft.cpp`,
`src/models/FGMassBalance.cpp`, `src/models/propulsion/FGTank.cpp`, and
`src/input_output/FGXMLElement.cpp` at JSBSim v1.3.3.

TST-348 adds five methods to the same user-run command above. These cover SI
and FRD conversion, both inertia-product conventions, analytic dry and gross
masses and inertia, unsupported options, and the actual C172P XML geometry
and fuel.

### Fixed-pitch propeller loads

`jsbsim_torch.models.read_fixed_pitch_propellers(model)` reads the mount from
each airframe thruster and the coefficient data from the referenced propeller
XML. The same reader works with the catalog and caller-supplied XML. Each
definition builds the existing batched `Propeller`, which can also be wrapped
by `DynamicPropeller` for an explicit shaft state. Air velocity is supplied
at the hub in body axes. The caller supplies the instantaneous CG and, when a
Mach table is present, the atmospheric speed of sound in m/s.

The reader supports direct-drive fixed pitch, the two internal one-dimensional
advance-ratio tables, their coefficient multipliers, and independent optional
helical-tip Mach tables. It converts the mount, orientation, and axial inertia
to SI. The propeller clamps table lookups at their endpoints. For shaft speed
`n` in turns/s, diameter `D`, and axial hub airspeed `V`, the tables use
`J = V/(nD)`. Thrust is `rho*n²*D⁴*CT` and aerodynamic power is
`rho*n³*D⁵*CP`. The XML-built propeller permits signed thrust and uses the
signed momentum-theory solution for induced velocity. The power coefficient
remains nonnegative. The optional JSBSim P-factor shifts the thrust application
point using disk-local crossflow, induced velocity, and spin.

The source semantics are in JSBSim v1.3.3
`src/models/propulsion/FGPropeller.cpp` and `FGThruster.cpp` and the C172P
`engine/prop_75in2f.xml`. The backend uses its existing body/shaft angular
momentum convention. P-factor is evaluated from the current stage with zero
displacement in zero crossflow. This subset covers nonnegative shaft rotation
and forward axial inflow, with zero RPM valid at zero axial inflow. Variable
pitch, gear reduction, RPM-dependent corrections, engine power and fuel
routing, and the native low-RPM start behavior are separate from the
fixed-speed propeller load evaluator.

TST-351 adds five methods to the [19-method XML suite](#xml-source-loading).
They check the actual C172P thrust and power curves and Mach corrections, an
independently specified yawed mount and P-factor, row-local sound-speed
rejection through the shaft, signed induced velocity, and unsupported XML.
This test uses analytical expectations. Complete aircraft assembly and native
flight comparison have their own acceptance criteria in TST-112 and VAL-002.

The targeted backend regression runs 26 existing checks for
aerodynamics, propeller, shaft, and JSON assembly behavior. Allow about
5–30 seconds on CPU and up to 1 GiB RAM. The command writes
`outputs/propeller-regression-cpu.log`.

```sh
(
  set -eo pipefail
  mkdir -p outputs
  PYTHONPATH=packages/jsbsim_torch/tests uv run --locked --no-sync --package jsbsim-torch \
    -m unittest -v test_aerodynamics_propeller test_shaft test_model_assembly \
    2>&1 | tee outputs/propeller-regression-cpu.log
)
```

### Powered airborne model

`build_piston_aircraft_simulation(aircraft, initial_body, initial_shaft_speed=...)`
uses the shared XML reader for engine, propeller, mass, and tank definitions.
Its state combines body state, absolute shaft speeds, delivered engine fuel
rates, and per-tank contents and withdrawal rates. Initial shaft speed inputs
are relative rad/s in engine order. Initial fuel is in kg and defaults to XML
tank contents. The same builder accepts direct relative XML paths through
`load_aircraft_xml(path, asset_root=...)` and catalog-selected sources.

The normally aspirated engine uses the JSBSim v1.3.3 `FGPiston.cpp` intake
impedance, swept-volume flow, mixture-efficiency correlation, pumping, and
friction model in SI. The XML `bsfc` supplies indicated specific consumption.
The native rated-condition calibration supplies it when the field is omitted.
Delivered fuel in kg/s determines the fuel/air ratio and indicated power.
The existing dynamic shaft integrates drive torque minus propeller load torque.
Each physics substep allocates requested fuel among the available XML
`<feed>` tanks in declared engine order. Same-priority tanks drain equally
until a tank's available supply is exhausted. Its shortfall is redistributed
among the remaining eligible tanks. The held per-engine deliveries govern
power during RK, and per-tank contents govern the stage mass and CG. The
`fuel_delivery` state records the delivery used in the last accepted substep.

Scope is a warm-running, direct-drive piston and fixed-pitch propeller with
fixed liquid tanks and subsonic air. The manifold uses the steady intake
equation, below-idle torque is bounded, and the model uses both magnetos.
Other engine subsets include manifold lag, starter and ignition transitions,
thermal state, boost, unequal tank priorities, and gear reduction. The
airframe XML reader rejects unimplemented declarations in active sections.
The existing airframe tank importer covers tanks with zero unusable fuel.

Supplying `locked_surfaces` on the same builder enables airborne
aerodynamics. The shared FCS importer reads summer, clipping, and
aerosurface scale declarations. Explicitly locked kinematic outputs use a
declared XML detent. Aerodynamic functions and tables use their XML source
units and native axis sums, then the builder converts forces and moments to
SI, rotates the wind-axis forces, and transports the wrench from AERORP to
the current CG. The function inputs include propeller induced velocity,
ground-effect height, and sampled angle-of-attack rate and stall hysteresis.
The alpha rate is a backward difference at the physical substep boundary.
This profile covers still-air flight and retracted flaps for the C172P task.
Ground contact, flap movement, and geodetic navigation are outside this
profile.

The architecture follows `../mjlab/src/mjlab/entity/entity.py` at
`48d6549`: configuration selects model data and initial conditions while
the runtime owns physical state. MuJoCo resolves its own actuators and
articulation from the model. The JSBSim importer binds the active XML FCS,
function signals, and fuel and shaft state to the PyTorch runtime.
Native source references are `src/models/propulsion/FGPiston.cpp`,
`src/models/FGPropulsion.cpp`, `src/models/FGAerodynamics.cpp`,
`src/models/FGAuxiliary.cpp`, and `src/models/flight_control/FGGain.cpp`
at the pinned JSBSim v1.3.3 commit.

### Tracking, training, and inference

`jsblab.tasks.build_track_env` uses the shared model builder and a task data
record. The C172P record sets fixed throttle, mixture, trim commands, and
flap detent. Heading and random-turn variants share observations and reward.
They use the local JSBGym reference order and units for 11 observations,
three directly commanded surfaces, STANDARD per-transition reward, a
299-transition finite horizon, 60 Hz physics, and 5 Hz policy updates.
Tracking uses NED ground velocity. The random-turn variant draws initial
heading and target independently by environment identity and episode.
The initial shaft is set to 2400 RPM in this warm-running airborne profile.
The local NED start and sampled aerodynamic history are explicit backend
choices. Exact JSBGym trajectory replay requires a matching physical model
and initialization. The task preserves the reference reward and terminal
budget separately from those changes.

CHG-060 uses the user-copied mjlab registry and typed CLI. Run
`uv run --locked --package jsblab train Jsblab-Heading-C172P`
for heading training. Following mjlab, `--log-root` defaults to `logs/rsl_rl`,
`--agent.experiment-name` to `c172p_track`, and optional `--agent.run-name`
adds a suffix to the local timestamp. Outputs go to
`<log-root>/<experiment-name>/<YYYY-MM-DD_HH-MM-SS>[_run-name]/`.
The printed path identifies the run; training has no `--output` flag.
Use `--env.scene.num-envs`, `--agent.max-iterations`, `--agent.num-steps-per-env`
and `--agent.seed` for the common mjlab training settings. Defaults are 64,
300, 24 and 42 respectively. Select `Jsblab-Turn-C172P` for the random-turn
variant. `--gpu-ids None` chooses CPU; `--gpu-ids '[0]'` selects one GPU.
The runner writes `params/env.yaml`, `params/agent.yaml`, normal event logs,
periodic `model_<iteration>.pt` and `exported/policy.pt`. `run.json` records
the flight task, model fingerprint and versions. Copied agent fields
`--agent.resume True`, `--agent.load-run` and `--agent.load-checkpoint`
select training-state continuation. Model, optimizer, normalization, iteration
and common step counter are restored; simulation/RNG trajectories start fresh.

Use `uv run --locked --package jsblab play Jsblab-Heading-C172P
--checkpoint-file CHECKPOINT` for checkpoint play and `--policy-file
RUN_DIRECTORY/exported/policy.pt` for exported-policy evaluation. The latter
does not construct a training runner. `--agent zero` selects the copied play
workflow's zero-action agent. The same action terms enforce bounds in all
paths. TST-363 checks actor updates, checkpoint/export equality and resume.
Complete commands are in [Get started](../docs/get-started.md); source reuse,
binding exceptions and acceptance are in [contract 25](25-copied-mjlab-flight-adaptation.md).

### Unified Milestone 2 acceptance

Run from the repository root after code changes are complete.

```sh
bash tests/integration/verify_milestone2.sh smoke
bash tests/integration/verify_milestone2.sh full
```

The smoke run verifies 32 aircraft methods including [level trim](29-level-trim.md), the full 246-method CPU backend
suite, and the 25-method port core (18 environment/PPO, three CLI, four task
methods), two tracking PPO updates, checkpoint/export and baseline rollouts,
and one resumed update. Allow about 1–5 minutes on CPU and up to 3 GiB RAM. It checks the
pipeline with a small rollout budget. The nested regression entry
`tests/integration/verify_piston_aircraft.sh` writes its source hashes, logs,
and backend summary under `outputs/piston-aircraft/cpu.*/`.

Full mode adds a JSBSim v1.3.3 C++ build and a short C172P trace comparison.
It needs the pinned local Git tag, CMake, and a C++17 toolchain. The current
trace records 12 physics steps with neutral surfaces, the fixed throttle
and mixture, and mirrored initial shaft speed and fuel. The engineering
limits are 3 ft altitude, 8 ft/s body velocity, 0.8 rad/s body rates,
250 RPM shaft speed, and 0.003 lb per-tank cumulative fuel burn over the trace.
These are initial bounded-drift thresholds for the modeled airborne profile.
The evidence records the complete native and backend traces and source
hashes. Native engine power and thrust are included as diagnostics.

Full training defaults to CUDA, 256 environments, 300 iterations, and 24
control steps per rollout. Set `JSBLAB_M2_DEVICE`, `JSBLAB_M2_ENVS`, or
`JSBLAB_M2_ITERATIONS` to select a machine or budget. On a desktop with a
compatible GPU, allow tens of minutes to several hours, up to 4 GiB RAM,
1–3 GiB VRAM, and a few GiB for the native build. CPU-only training can take
longer. Evaluation uses a held-out seed, 16 environments, and 299 steps.
The trained policy must have zero physics faults, higher mean STANDARD
reward, a higher fraction of samples within 150 ft and 8 degrees, and no
more altitude-limit terminations than zero action. Both modes write
`status.tsv`, logs, checkpoint/export files, and evaluation JSON under
`outputs/milestone2/<mode>.*/`. Actor progress, resume, export equivalence,
trajectory tolerances, and tracking quality remain Pending user execution.

## Generic action and reset interfaces

CHG-060: the concrete APIs in the historical CHG-041/042 port notes below
are superseded by the copied mjlab APIs and [flight binding contract](25-copied-mjlab-flight-adaptation.md).
Use current scripts and TST-360/361 rather than the older reduced API examples.

CHG-041 copied the following files from `thirdparty/mjlab` at commit
`447b0edb93844cc6ea25ff1a0aab8dd8ee173730`. Each copy was compared with the
original before applying the adaptations. The Apache license and source notices
follow [the initial port](22-jsblab-environment.md#port-source).

| Path under `src/mjlab/` | Source Git blob | Reused structure |
| --- | --- | --- |
| `managers/action_manager.py` | `ab275d364b31dc0cf77574f46d9b98dc0d945ad3` | Named action terms, flat policy slices, and row-local history reset. Route commands directly to the backend layout. |
| `managers/event_manager.py` | `726396fc5ddbea2d9bc584c1a75fcbc7994bf6ff` | Ordered dispatch at reset with concrete environment indices. Prepare an owned backend state candidate with the backend random stream. |

`ManagerBasedRlEnvCfg.actions` maps backend control names to `ActionTermCfg`.
The mapping's insertion order determines policy columns. The backend layout
determines simulation columns and configured physical units. Every nonempty
control appears exactly once in `actions` or `fixed_controls`. Each action
term can apply scalar or per-column scale and offset with optional
post-transform bounds. `clip_actions` applies to the policy input before
those transformations. With `actions=None`, the policy directly uses the
backend order, as in the initial environment. `action_manager.action` and
`prev_action` record raw policy inputs. `last_action` and the transition's
`processed_actions` carry the held backend command. A reset clears selected
action history rows. Nonfinite inputs retain the backend's row-level fault
semantics.

`ManagerBasedRlEnvCfg.reset_events` composes optional `EventTermCfg` reset
hooks. Each callback receives a `ResetContext` containing the selected row
IDs and a candidate `FlightState`, copied from the simulator's constructor
state by `Simulation.read_initial_state`. Callbacks run in declared order and
may mutate only the candidate. `uniform()` keys draws by the runtime seed,
environment identity, the episode being entered, the term's stream ID, and an
explicit counter. Assign an unused uint32 stream ID to each term and distinct
counters to distinct draws within that term. Resetting subsets in different
orders preserves each environment's samples.

Construction uses the current episode key. Later manual and automatic resets
use the next episode key. An explicit `reset(state=...)` supplies the exact
candidate and bypasses events. The runtime validates and commits the candidate
before advancing its episode keys. These hooks cover initial-state
randomization. Model-parameter updates, commands, curricula, and
time-triggered events retain their own lifecycle requirements.

## Observation history, delay, and noise

CHG-042 copied and compared the following modules from the same local mjlab
snapshot before applying the adaptations. The [initial port](22-jsblab-environment.md#port-source)
records the upstream license.

| Path under `src/mjlab/` | Source Git blob | Reused structure |
| --- | --- | --- |
| `utils/buffers/circular_buffer.py` | `06cc771101d2743ee31074d66346f0334e53bff9` | Time-first circular storage, chronological reads, and row-local backfill. The initial frame fills every slot, so subsequent appends write one slot. |
| `utils/noise/noise_cfg.py` | `7abd30e822fd4a2c5c7d3661c6a68116bd80da80` | Additive uniform and Gaussian transforms with scalar or feature-wise parameters. Draws use the backend's existing `CounterRandom`. |

`ObservationTermCfg.history_length` holds up to that many control frames.
The default of zero exposes one frame. `delay_steps` fixes the lag in control
steps. Each term returns its selected frames oldest first, with features in
their existing order within each frame. The group concatenates these flattened
term histories in declaration order. The first frame fills the window, so
all history features are defined from reset onward.

The environment appends a frame after advancing physics and before auto-reset.
The completed row's final observation preserves its pre-reset history. Manual
and automatic resets backfill the selected rows with their new initial frame
without advancing continuing rows. `get_observations()` reads the cached
snapshot without updating the buffer or sampling noise.

Set `enable_corruption=True` on an observation group to apply its terms'
`UniformNoiseCfg` or `GaussianNoiseCfg` from `jsblab.utils.noise`. The
processing order is raw value, additive noise, clipping, scaling, then delay
and history. Noise parameters use the raw term's units. A uniform range with
equal endpoints or a Gaussian with zero deviation adds a fixed bias.
Nonfinite current measurements mark the row as faulted even when the configured
delay still displays a previous finite sample.

Noise draws use the runtime seed, environment identity, physics tick, episode,
and term stream. Choose distinct stream IDs for independent measurements and
other random processes. Reusing a stream intentionally shares draws between
matching terms. Observation groups default to clean inputs for evaluation.
Multirate sensing, stochastic delay, and dropout retain separate requirements.

## PPO timeout value target

Select `jsblab.rl:FinalObservationPPO` as `algorithm.class_name` in the
rsl-rl runner configuration. On truncated episode ends, it adds
`gamma * V(final_obs)` to the reward stored for PPO. The done mask still
ends the trajectory and prevents the next episode's observations from
entering that value target. True terminations keep their unbootstrapped
environment reward. Continuing rows use rsl-rl's regular advantage
recursion. Logged environment rewards retain their original values. The
critic's recurrent state is restored after the additional value evaluation,
then reset for completed rows by the parent rollout hook.

CHG-043 inspected `thirdparty/mjlab/src/mjlab/rl/runner.py` at the recorded
mjlab snapshot. That class adds save/export behavior. The Milestone 1 proof
uses rsl-rl's public `OnPolicyRunner` and extends only its PPO step hook.
The verified interface target is the workspace's rsl-rl 6.1.0 contract.
[VecEnv contract](https://github.com/leggedrobotics/rsl_rl/blob/v6.1.0/rsl_rl/env/vec_env.py)
and [PPO rollout behavior](https://github.com/leggedrobotics/rsl_rl/blob/v6.1.0/rsl_rl/algorithms/ppo.py).

## User-run verification

TST-341 checks ordered affine mapping and bounds, held controls, fixed channels,
managed history, and rejection of invalid layouts or nonfinite policy rows.
TST-342 checks randomized reset order, explicit-state precedence, and invalid
candidates. TST-343 checks history ordering, lag, reset backfill, and final
snapshots. TST-344 checks additive noise, replay, and configuration validation.
TST-345 checks hand-calculated targets for terminal, timeout, and continuing
rows in the same batch, missing final observations, and GRU critic state
isolation. TST-346 runs one synthetic PPO update through `OnPolicyRunner` and
checks that finite policy parameters change.

Run the three groups from the checkout root. The CPU and CUDA modes use the
installed locked workspace. CUDA mode defaults to `cuda:0` and supports
`JSBLAB_ACCEPTANCE_CUDA_DEVICE` for choosing another CUDA device.

```sh
bash tests/integration/verify_milestone1.sh cpu
bash tests/integration/verify_milestone1.sh isolated
bash tests/integration/verify_milestone1.sh cuda
```

| Mode | Evidence and acceptance | Estimated resources |
| --- | --- | --- |
| `cpu` | 23 environment/PPO tests and 245 backend methods with no failures, errors, skips, or expected failures. Both native precision reports pass all 12 metrics. The zero-wrench throughput report records positive throughput and zero faulted rows. | 1–3 minutes, about 1–3 GiB host RAM, CPU only. |
| `isolated` | uv installs the backend independently. TST-109 matches the import to the installed wheel manifest, checks the absence of jsblab and rsl-rl, and exercises public JSON model load, batched advance, and selective reset. | About 1–3 minutes with cached dependencies. A cold install may download and cache several GiB of Torch and compatible dependencies. CPU only. |
| `cuda` | 245 backend methods on the selected CUDA device with strict device reporting. Both native precision reports pass all 12 metrics. Record the same zero-wrench throughput workload on CUDA. | About 1–5 minutes, 1–3 GiB host RAM and roughly 1–3 GiB device memory for the CUDA runtime plus test allocations. |

Each group produces a fresh `outputs/milestone1/<mode>.*` directory with
`status.tsv`, per-check logs, and source manifests. Backend regression,
native comparison, and throughput also write structured JSON reports.
CPU and CUDA native comparisons reuse the archived v1.3.3 dataset with SHA-256
`096ff4f3ac3e696f945f12657cf044afdc69ca6d1837c614ea1cf7756898e10d`
and the existing metric tolerances. A native rebuild is only needed to
regenerate the archived baseline. [Native baseline provenance](test-results/2026-12-12-native-comparison-matrix.md).

For TST-228/229 manual review, check the module and license sources, dependency
direction, documented backend support, and separation of the synthetic checks
from the C172P demonstration. Record the review and the three run directories
in the [implementation ledger](implementation-status.md) to close Milestone 1.
