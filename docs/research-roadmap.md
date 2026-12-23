# Related research and development roadmap

Review date: 2026-12-14 (Asia/Shanghai).

This guide explains the projects summarized in the [README](../README.md#related-research)
and turns their lessons into a staged plan for jsblab. It distinguishes research
questions, reported experiments, repository features and proposed applications.
It is a development guide, not an implementation-status ledger or a reproduction
of the cited experiments.

Traceability: SCP-002/005–008/010–014/022/023, APP-001–009,
ENV-015–017, VAL-001–009, TST-390/391/393/394 and CHG-079/080/082. Detailed implementation and verification
status remains in [the requirements ledger](../requirements/implementation-status.md).

## Research landscape

| Research direction | Central question | Main references |
| --- | --- | --- |
| Parallel simulation and training | How can aircraft dynamics and sampling scale without a CPU bottleneck? | NeuralPlane, Planax, FALCON-S |
| Control and robustness | Which controller works under which commands, disturbances and constraints? | FW-JSBGym, FALCON-S, TensorAeroSpace |
| Hierarchical and multi-aircraft decisions | How should low-level control and higher-level decisions share responsibility? | NeuralPlane, Planax |
| Differentiable policy learning | When do physics gradients improve learning, and how should other objectives be handled? | DiffAero |

GPU-parallel fixed-wing dynamics alone already has published precedents. Useful
questions for jsblab include how faithfully a declared JSBSim subset is ported,
how components transfer across aircraft, and whether learned control improves
measured outcomes over mature baselines. These are candidate research questions;
novelty and performance require evidence rather than a feature checklist.

## Project studies

### NeuralPlane: scalable fixed-wing simulation and task hierarchy

[NeuralPlane's NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/af97b61e9fef8f55e32a2602af364d8c-Paper-Datasets_and_Benchmarks_Track.pdf)
studies large-scale fixed-wing simulation and RL. Its experiments include F-16
and small-UAV dynamics, control and tracking, while the
[repository](https://github.com/xuecy22/NeuralPlane) also describes planning and
multi-aircraft environments.

The important distinction is between direct surface control and higher-level
planning over an existing controller. That separation lets the same aircraft
support different learning problems. Its million-aircraft timing is a batched
simulation measurement, not a claim about complete training at that scale.

For jsblab, inspect task layering and benchmark methodology. Keep aircraft
parameters in registered data and report physics-only timing separately from
environment sampling and PPO training.

### AeroPlanax / Planax: JAX and multi-agent organization

The [Planax repository](https://github.com/xuecy22/AeroPlanax) describes pure-JAX
six-DOF dynamics, aerodynamic interpolation, PPO/MAPPO, formation tasks and
hierarchical self-play. Tacview export supports replay analysis.

Its useful design topic is the organization of state, batch dimensions and
agent interactions for compilation and vectorization. This review did not
confirm a separate formal paper establishing comparative experimental results;
repository feature descriptions should be treated accordingly.

For jsblab, review `dynamics/`, `interpolate/` and environment boundaries as
design references. Keep the PyTorch backend and rsl-rl integration; do not add
JAX or replace the existing training lifecycle just to copy an example.
Multi-agent support needs an explicit contract beyond independent VecEnv rows.

### FALCON-S: near-ground physics and matched controller evaluation

The [2026 FALCON-S preprint](https://arxiv.org/html/2609.06046v1)
studies fixed-wing flight near the ground using six-DOF physics, semi-empirical
ground effect, actuator dynamics, sensing and environmental disturbances.
It reports Torch/Warp execution and comparisons among LQR, MPPI, PPO, SAC and
TD3 on altitude and attitude-maneuver tasks.

Its cross-simulator evidence has different meanings: JSBSim free-flight traces
compare selected physical outputs; X-Plane controller transfer provides
qualitative robustness evidence. Neither establishes equivalence across all
aircraft or operating conditions.

For jsblab, adopt matched task conditions and explicit model assumptions.
Aerodynamic ground effect and mechanical ground contact are separate features;
having contact components does not establish a near-ground aerodynamic model.

### FW-JSBGym: comparative control under wind disturbances

[FW-JSBGym](https://github.com/Akkodis/FW-JSBGym) accompanies
[a study of PID, PPO, SAC and TD-MPC](https://arxiv.org/html/2409.17896v1).
The study separates ordinary and difficult attitude references, stochastic
turbulence and gusts. It also measures actuator fluctuation and investigates
action smoothing.

PID is a strong nominal baseline. TD-MPC performs particularly well for the
tested deterministic nonlinear references, but its advantage does not persist
uniformly under wind disturbances. Adding disturbance training alone therefore
does not establish general robustness.

For jsblab, prioritize reproducible reference commands, tuned baselines,
tracking metrics and actuator smoothness. Keep turbulent-wind and gust scenarios
separate, and document the disturbance information available to each controller.

### Gym-JSBSim: reference environment and task semantics

[Gym-JSBSim](https://github.com/Gor-Ren/gym-jsbsim) wraps native JSBSim with
observations, actions, rewards and episode rules. It provides altitude/heading
maintenance and turn-to-heading tasks with C172P, F15 and A320 configurations.
Its main contribution here is reusable environment/task structure rather than
a new controller or GPU-native dynamics.

For jsblab, retain it as a reference for property mappings and task semantics.
Compare the actual implementation of angles, units, reward and termination
rather than relying on a task's name. The adopted native PyTorch/rsl-rl interface
does not require its Gym wrapper.

### TensorAeroSpace: model and controller comparison toolkit

[TensorAeroSpace](https://github.com/TensorAeroSpace/TensorAeroSpace) combines
aerospace models, classical control, adaptive dynamic programming and deep RL.
Its documented uses include tracking, hybrid control and fault-tolerant control.
It is a toolbox supporting multiple studies rather than one experiment with
a single conclusion.

The repository describes its core six-DOF dynamics as NumPy-based; PyTorch
agents do not imply GPU-native physics. Model and controller maturity must be
assessed individually.

For jsblab, review parameter provenance, controller comparisons and damage
scenario definitions. Reuse relevant mature algorithms without importing the
entire algorithm catalogue or changing backend independence.

### DiffAero: differentiable simulation and hybrid learning

[DiffAero's paper](https://arxiv.org/html/2509.10247v1) studies GPU-native
quadrotor physics and sensing for position control, avoidance and racing.
It compares differentiable and RL methods and introduces SHA2C, combining
physics-gradient optimization with other policy-learning objectives.

The paper evaluates model abstractions as well as algorithms. Deployment
examples use a point-mass policy producing acceleration commands, with PX4
handling lower-level attitude and thrust control. Real-flight evidence therefore
does not imply a learned end-to-end motor controller.

For jsblab, inspect model abstraction and policy/control boundaries first.
PyTorch tensor execution alone does not establish valid rollout gradients;
differentiable training needs its own interface and gradient acceptance.
The [repository](https://github.com/flyingbitac/diffaero) also marks a simplified
quadrotor variant TODO, illustrating why feature counts need source inspection.

## Task organization

The task tree follows objectives rather than research workstreams or algorithms.
The user's final name for the merged rate/attitude/flight-state family is
`basic_control`, rather than separate `attitude` and `flight_state` packages or
the broader name `control`.

| Family | Objective and boundary |
| --- | --- |
| `basic_control` | Follow basic body-rate, attitude or flight-state commands. C172P examples include altitude and ground track, Cruise and pitch/heading/TAS Control. |
| `tracking` | Follow a supplied position/path/timed-trajectory reference. Distinguish point arrival, path following and time-parameterized tracking in each task contract. |
| `takeoff_landing` | Control phase-specific takeoff, approach, flare and ground interaction. |
| `navigation` | Select destinations, routes or actions for search/obstacle-aware missions, possibly over a lower-level tracking/controller layer. |
| `multi_agent` | Coordinate or compete with aircraft interacting in a shared world; independent batch rows are not sufficient. |

Only basic_control contains registered tasks. The other four packages are
documented scaffolds, not implemented environments. Within a family, follow
mjlab's shared environment factory, `mdp/` terms and per-aircraft
`config/<aircraft>/{__init__,env_cfgs,rl_cfg}.py` organization. Keep physical
assets outside task configuration and reuse cross-task functions in `envs/mdp`.
Vary wind, uncertainty and degradation through scenario configuration instead
of duplicating the family tree. Sharing a family does not require identical
actions, observations or rewards across control levels.

The [task layout](../packages/jsblab/src/jsblab/tasks/README.md) gives the concrete
tree; [contract 28](../requirements/28-task-organization.md) maps old sources and
documents user-run regression commands. Task IDs, experiment names and existing
numeric contracts are preserved by the relocation; runtime checks remain Pending
user execution. Historical module paths in archived evidence are not rewritten.

## Staged development plan

The [Milestone 3 contract](../requirements/32-hierarchical-flight-control.md)
defines the requested P0–P5 development order and acceptance: controller policy
interface and evaluation, basic control, hierarchical tracking, disturbance
robustness, navigation and multi-aircraft tasks. This workstream spans the
existing objective-based families.

The stages are cross-cutting development workstreams, not task directories or
completion claims. The README additionally
shows the user-requested dated method/reuse/capability summary; its status source
is the [roadmap snapshot in the ledger](../requirements/implementation-status.md#roadmap-capability-snapshot-chg-080).
The stages refine the existing
[application requirements](../requirements/06-uav-applications.md) and
[validation requirements](../requirements/07-validation-and-milestones.md);
they do not replace milestone acceptance or set new numerical thresholds.

### Stage 1: basic control and fair comparisons

Scope: reusable attitude/rate and flight-reference tracking tasks, followed by
path/waypoint tasks as their interfaces stabilize (APP-001–003/005).

Method choice: prefer PID/LQR for nominal stabilization and mature energy/path
control for routine tracking. PPO supplies a learned comparison; a learned
correction over classical control is another candidate when a concrete gap is
identified. These are method recommendations, not claims that every controller
is integrated. The copied mjlab registry, managers, VecEnv adapter and runner
lifecycle already provide the shared framework. Current C172P policy evidence
compares with zero actions, not tuned classical control.

- Reuse mature control implementations suitable for the selected control level.
  Start with classical stabilization/tracking and PPO under identical plant,
  commands, actuator limits and observation availability.
- Separate zero-action sanity baselines from tuned controller baselines.
- Define shared reference generators, error metrics, episode conditions and
  controller execution rates through configuration.

Deliverable: a repeatable controller comparison with frozen metrics and task
conditions, plus reusable task/control components. Track error, transients,
constraint violations, failures and action smoothness, not reward alone.

### Stage 2: dynamics credibility and training efficiency

Scope: declared physical subsets, offline native references and reproducible
performance measurements (SCP-002/006, APP-007, VAL-001–004).

Method choice: use numerical comparisons and controlled performance experiments,
not RL as a substitute for physics validation. Reuse mjlab's batched execution
and logging structure; its MuJoCo/Warp plant is a different physical reference.
Existing backend/native records are limited to their declared models, modules,
devices and source revisions.

- Compare component outputs and bounded aircraft trajectories against the fixed
  JSBSim baseline, recording frames, units, integration settings and tolerances.
- Measure physics stepping, environment sampling and end-to-end training
  separately; record batch size, device, precision, synchronization, memory and
  enabled model components.
- Report wall-clock cost to reach a stated control-quality target as well as
  environment steps per second.

Deliverable: a supported-envelope/reference record and a benchmark protocol.
Throughput does not establish physical fidelity or controller quality. Stages
1 and 2 can proceed together as each task exposes its model prerequisites.

### Stage 3: robust, adaptive and fault-tolerant control

Scope: wind, uncertain parameters, mass/CG variation and actuator degradation
(APP-006 and the applicable physical-component contracts).

Method choice: compare robust/adaptive or predictive control with randomized RL
and, where appropriate, classical control plus learned correction. The copied
event/curriculum managers and observation noise/history/delay tools provide
reusable mechanisms. They do not themselves supply a validated wind, physical
damage or controller-reconfiguration experiment. Existing backend wind, fuel,
mass and actuator modules are foundations for such tasks.

- Separate constant wind, gusts, stochastic disturbances and parameter changes.
- Define physically meaningful degradation, severity ranges and whether the
  remaining aircraft is controllable; distinguish these from numerical faults.
- Keep training distributions and held-out evaluation conditions explicit.
  Compare classical, learned and combined controllers with equal information.

Deliverable: scenario-based robustness reports with error distributions,
constraint/failure rates, recovery behavior and actuator activity. Fuel loss
does not imply slosh or arbitrary moving payload support; add such models only
when an identified task requires them.

### Stage 4: multiple configurations and complex flight

Scope: additional aircraft/propulsion types and more demanding flight phases
(APP-003–005/008).

Method choice: begin each new configuration with mature hover/cruise control.
Consider nonlinear MPC, RL or hybrid control for coupled maneuvers and transitions
only inside a validated model envelope. Reuse mjlab's configuration, registry
and manager lifecycle; provide flight dynamics through jsbsim_torch rather than
robot plant models. Generic force/contact components alone do not constitute a
complete multirotor, landing or recovery task.

- Express aircraft variation through assets, registration and configuration over
  shared physics and tasks. Add a new component only for a reusable capability.
- A practical next configuration is a multirotor with validated propulsion,
  allocation and actuator dynamics; establish hover and tracking before agility.
- Gate fixed-wing takeoff/landing on contact and airframe validation, recovery
  on the relevant aerodynamic envelope, and VTOL/rotorcraft on their required
  coupled models. These are distinct prerequisites.

Deliverable: another configuration using the common loading/training lifecycle,
with explicit model and task acceptance. This stage can branch once its required
foundations are sound; it need not wait for every fixed-wing maneuver.

### Stage 5: hierarchical decisions, perception and multiple aircraft

Scope: navigation, perception-driven interaction and eventual multi-aircraft
tasks (APP-008/009).

Method choice: prefer mature planning and reused low-level control for known
missions; investigate hierarchical or multi-agent RL for more complex decisions.
mjlab command/observation lifecycle is reusable, while its camera/raycast
implementations depend on MuJoCo/Warp and remain port references. Native flight
perception and multi-aircraft task contracts are not established by preserving
those files.

- Reuse established low-level control while studying higher-level decisions.
  State which layer a policy controls and what timing/limits apply.
- Introduce native flight sensing, geometry and collision semantics before
  claiming perception/avoidance capability. A browser viewer is not a camera
  observation or a validated sensing pipeline.
- Define agent identity, shared-world interaction, communications, rewards and
  reset semantics separately from the batch of independent environments.
  Evaluate any multi-agent training integration as its own requirement.

Deliverable: bounded navigation or interaction tasks with explicit sensing and
agent contracts. Multi-agent or differentiable training is not implied by
the existing rsl-rl adapter or batched Torch backend.

## Architecture and reuse rules

### mjlab source references for the status columns

The following paths resolve from the repository root into the adjacent checkout.
They were inspected as source references, without importing or executing them.
The reuse map in [contract 25](../requirements/25-copied-mjlab-flight-adaptation.md)
records what was ported; the implementation ledger records execution evidence.

| Area | Adjacent mjlab source | Reuse and adaptation boundary |
| --- | --- | --- |
| Task/training lifecycle | `../mjlab/src/mjlab/rl/runner.py`, `rl/vecenv_wrapper.py`; registry/CLI paths recorded in contract 25 | Reuse the runner/VecEnv/task workflow; bind the flight environment and model identity. |
| Randomization and curricula | `../mjlab/src/mjlab/managers/event_manager.py`, `curriculum_manager.py` | Reuse term scheduling and lifecycle; define physical wind/parameter/degradation terms against the flight backend. |
| Observation processing | `../mjlab/src/mjlab/managers/observation_manager.py`, `utils/noise/`, `utils/buffers/` | Reuse noise/history/delay mechanisms; preserve flight RNG and fault contracts. |
| Plant ownership | `../mjlab/src/mjlab/sim/sim.py` | Reuse ownership/lifecycle concepts; the MuJoCo/Warp implementation is not a JSBSim tensor plant. |
| Camera/raycast sensing | `../mjlab/src/mjlab/sensor/camera_sensor.py`, `raycast_sensor.py` | Backend-bound implementations require flight-specific geometry/rendering connections before becoming native sensors. |

### Package and workflow boundaries

Keep `jsbsim_torch` responsible for batched physics and model/runtime contracts;
keep tasks, rewards and training in `jsblab`. Preserve the common registry and
loader instead of aircraft-specific entry points. Reuse mjlab's applicable
configuration, managers, CLI and lifecycle, adapting only documented flight
requirements. The local `../mjlab/README.md` was consulted for the existing
framework/documentation boundary; this guide introduces no alternative runtime.

Review references at the component level before reuse, including provenance,
license and physical assumptions. No listed project is added as a dependency
by this roadmap. New numerical gates and executable checks should be specified
with each concrete implementation change rather than invented for this guide.

## Evidence and review

Consult the [implementation ledger](../requirements/implementation-status.md),
[test index](../requirements/test.md) and
[Milestone 2 evaluation record](../requirements/test-results/2026-12-13-policy-acceptance.md)
for current capability and historical execution evidence. The recorded policy
comparison uses a zero-action baseline; it is not evidence of superiority to a
tuned PID, LQR, TECS or MPC controller.

TST-390 reviews source attribution, both README tables, stage ordering,
requirement links and evidence boundaries. TST-391 reviews the recommended
methods, distinct mjlab/jsblab status columns, local source references and
agreement with the dated capability ledger. Both are manual documentation
reviews with status **Planned** (pending user manual review). This change adds no
executable tests, changes no runtime/dependencies and runs no simulation,
training, inference, benchmark or numerical comparison. Later verification is
performed by the user unless explicitly authorized otherwise.
