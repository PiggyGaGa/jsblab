# Milestone 3 — Reusable Flight Control and Hierarchical RL

## Objective and scope

Build command-conditioned fixed-wing control policies and compose them with
guidance and mission policies. Validate shared functionality using C172P and
later aircraft registrations. Task families remain organized by flight objective.
The six priorities below are the incremental development and acceptance order.

| Priority | Requirement | Deliverable | Acceptance |
| --- | --- | --- | --- |
| P0 | CTL-001/002 | Shared policy callable, classical feedback baseline, tracking recorder and matched comparison | Classical and learned policies use the same action terms, observations, reset lifecycle and evaluation settings. |
| P1 | CTL-003 | Basic flight control | Track pitch, heading and TAS over independently sampled commands. Improve sustained joint tracking of altitude, track and speed in Cruise. |
| P2 | CTL-004 | Hierarchical control, waypoint and trajectory tasks | A frozen exported control policy runs in a higher-level action term with an independent command period. Validate timed path and position feedback, resets and policy identity. |
| P3 | CTL-005 | Disturbance and domain randomization | Match nominal and held-out wind, gust, parameter and observation scenarios for classical and learned controllers. |
| P4 | CTL-006 | Complex navigation | Avoid obstacles and follow feasible routes under a validated sensing and flight-envelope contract. |
| P5 | CTL-007 | Multi-aircraft tasks | Shared-world agent interactions, formation and cooperation with scoped resets and per-agent observations. |

Takeoff and landing remain an objective-based family with its own ground and
flight-phase requirements. The plan uses the existing task registry rather than
introducing a second family hierarchy.

## Policy and evaluation contract (P0)

The task registry may provide a `FlightPolicyCfg` for a classical baseline.
It builds a callable that consumes the physical actor observation group and
returns raw batched actions `[N, A]` on the environment device. The regular
`play --agent trained` path uses the same contract. Exported TorchScript
loading is shared and checks the original task and backend model ID. Checkpoint
training, resume, observation normalization and policy export continue to use
rsl-rl. No new training framework is required.

The first baseline is a configurable cascaded PD feedback policy:

- Ground-track or heading error produces a bounded bank target.
- Altitude error and climb rate produce a bounded pitch target about trim,
  or the supplied pitch error produces the target directly.
- Body rates damp the roll and pitch control outputs. Body lateral velocity
  and approximate coordinated-turn rate supply rudder feedback in still air.
- TAS error produces a trim-relative throttle correction where a power action
  is configured. Gains, actuator directions and observation columns are data.

The baseline uses the same `NamedControlAction` clipping and offsets as PPO.
It is a stateless reference controller with initial gains. Performance and gain
tuning require user-run evaluation. Its ground-relative sideslip approximation
is only appropriate to the current still-air cases. TECS, L1 guidance,
integral action and learned residuals can extend this contract in later stages.

`TrackingEvaluationRecorder` configures error columns, tolerances, angle periods,
window and hold duration over the existing `TrackingStatistics` implementation.
It consumes committed terminal samples and tracks each termination reason.
The Heading and Cruise recorder keeps its original summary fields. Generic
comparisons require matching task, backend model, batch size, seed, control
period, device, physics mode, episode policy, requested samples and thresholds.
Mean reward is recorded alongside tracking quality. Report MAE, RMSE, tail
drift, individual/joint tolerance coverage, sustained hold, reset counts and
action smoothness. A short smoke rollout establishes interface behavior only.

## Basic-control contract (P1)

`Jsblab-Control-C172P` is the first pitch/heading/TAS control example. Its
command term samples independently per environment and episode. The command
is held during the episode in the initial task configuration. The task
preserves the 60 Hz physics / 5 Hz policy schedule and uses a finite 60 s
training episode, a separate unlimited play configuration and a safety envelope.
The pitch, heading and airspeed tolerance scales are declared in the shared
configuration factory. The reward includes the worst-channel score to favor
joint performance. See the [task guide](../docs/tasks/Jsblab-Control-C172P.md)
for the complete contract, commands and initial quality gates. The legacy
Heading, Turn and Cruise action/observation and reward definitions retain
their existing semantics.

P1 acceptance also requires a Cruise experiment resolving the previously failed
joint tracking measurement in contract 30. The first result informs the
controller and task refinements. A single trained policy need only operate
within its declared command and aircraft envelope. Cross-aircraft transfer
requires separate evidence.

### User-run P0/P1 smoke evidence (2026-12-23, CHG-114)

The user ran CPU and CUDA on the preceding CHG-114 working tree with Git HEAD
`0e8f726c6757cef57aeff6dce2a45368aa4680f3`. The source status is captured in
each evidence directory; this was an uncommitted implementation snapshot.

| Suite | Methods | Result |
| --- | ---: | --- |
| `test_flight_control` | 4 | Passed |
| `test_cruise` | 6 | Passed |
| `test_flight_reset` | 5 | Passed |
| `test_track_task` | 4 | Passed |
| `test_cruise_training` | 2 | Passed |
| `test_ported_training` | 1 | Passed |
| Total CPU | 22 | Passed |

CPU evidence: `outputs/milestone3/cpu.eM72Te/`. CUDA evidence:
`outputs/milestone3/cuda.ualgCm/`. Torch 2.14.1, rsl-rl-lib 6.1.0,
jsbsim-torch 1.3.3 and CUDA Graph execution were recorded for CUDA training.
The smoke run performed two PPO updates (12,288 transitions, 256 rows,
24 steps/update). It exported `policy.pt` and evaluated 16 rows over 60 s
with seed 100. Classical feedback was evaluated under the same settings.

| Metric | Two-update PPO | Classical feedback |
| --- | ---: | ---: |
| Pitch MAE (deg) | 6.684 | 0.711 |
| Heading MAE (deg) | 46.905 | 1.875 |
| TAS MAE (m/s) | 3.237 | 0.698 |
| Joint fraction in band | 1.35% | 94.29% |
| Longest joint hold (s) | 3 | 60 |
| Rows with 20 s joint hold | 0/16 | 16/16 |
| Flight envelope terminations | 28 | 0 |
| Physics/observation faults | 0/0 | 0/0 |

`comparison.json` (SHA-256 `e8b7f5310e1f4915e20d9e4f5b458cb7c0822a76affba8e6504e726d78b66452`)
Passed its two no-fault checks. P0 and P1 smoke integration are accepted at
this source snapshot (TST-446–449). The classical result meets the proposed
Control quality thresholds for one seed. The two-update PPO is not a full
training experiment; P1 policy-quality acceptance TST-450 remains pending.

### Conditioned PPO startup and joint Cruise (CHG-115)

The smoke log reports initial mean reward -654.35, then -1039.89, with action
rate reward log terms -10.9786 and -19.0625. Running normalization in the
installed rsl-rl 6.1.0 starts with zero mean and unit variance and updates
after the first complete PPO rollout (`rsl_rl/algorithms/ppo.py::update`,
`rsl_rl/modules/normalization.py::EmpiricalNormalization`). Physical observations
include height near 5,000 ft and forward velocity near 164 ft/s. This creates
a plausible source of abnormally large raw network outputs before the first
normalization update. These logs do not uniquely identify all failure causes.

CTL-003 now includes reusable optional `initial_observation_std` in the
runner configuration. For fresh training, initialize rsl-rl's public
actor/critic observation normalizers with the reset batch and symmetric
physical-scale samples `x - std`, `x + std`. The samples preserve the reset
mean and add the configured variance; they only seed moments and never enter
the environment or PPO rollout storage. The existing normalization and
checkpoint/export semantics remain in use. Restored policies keep saved
statistics. The C172P configured priors are in `config/c172p/rl_cfg.py`.

For fresh Control and Cruise-Joint training, reuse mjlab's existing
`RslRlVecEnvWrapper.clip_actions` to limit raw environment actions to ±1.
Initialize Gaussian exploration at 0.10 with allowed standard deviation
0.02–0.25. The four-action squared change penalty is bounded to 0.16 per
control transition. The underlying normalized surface and trim-relative
throttle mappings remain in use. The new Control reward includes a one-shot
-2 envelope termination penalty. Re-train for the revised objective.

The shared `joint_tracking` and `flight_envelope` terms serve Control and
`Jsblab-Cruise-Joint-C172P`. Cruise-Joint retains the original Cruise
state/action interfaces, reduces individual positive weights proportionally
to 65%, assigns 35% to the minimum of the three tracking scores and adds a
configured flight envelope plus one-shot termination penalty. The historical
Cruise registration and its rewards remain available. The new task has its
own ID and experiment, preventing accidental reuse of an old Cruise policy.
See the [Cruise-Joint guide](../docs/tasks/Jsblab-Cruise-Joint-C172P.md).

Reuse sources: `../mjlab/src/mjlab/rl/vecenv_wrapper.py::step`,
`../mjlab/src/mjlab/envs/mdp/rewards.py::action_rate_l2` and `is_terminated`,
and the installed rsl-rl public `MLPModel.update_normalization` API. Initial
moment seeding handles the flight-specific physical scales without changing
the physical observation/telemetry contract or creating a new normalizer.
No dependency changes. Tests TST-454–456 remain Pending user execution.

## mjlab and NeuralPlane references

- `thirdparty/mjlab/src/mjlab/scripts/play.py`, `viewer/base.py` and
  `tasks/registry.py`: the existing callable policy and registered environment
  pattern. Extend the port with optional classical baseline configuration.
- `../mjlab/src/mjlab/managers/action_manager.py` and
  `envs/mdp/actions/differential_ik.py`: action processing and feedback-based
  action terms. Reuse `ActionManager` and `NamedControlAction`; a future
  hierarchical action term will map target commands into these actions.
- `../mjlab/src/mjlab/managers/recorder_manager.py`: lifecycle of recorders.
  Adapt only the committed JSBSim observation/reset timing.
- [NeuralPlane](https://github.com/xuecy22/NeuralPlane) and its
  [paper, Appendix A.3](https://papers.nips.cc/paper_files/paper/2024/file/af97b61e9fef8f55e32a2602af364d8c-Paper-Datasets_and_Benchmarks_Track.pdf#page=19):
  the pitch/heading/speed control task and reuse of a pretrained policy by
  a higher-level planner. Task sampling, physical units and gains follow
  jsblab's declared aircraft envelope and existing interfaces.

The P2 schedule must retain the accepted held-control physics and CUDA graph
execution. Multiple lower-level control calls can occur per upper-level step;
no new flight physics implementation is required. Future observation/action
composition must explicitly check policy compatibility and reset recurrent
memory per environment. P3–P5 require their own scenario and acceptance records.

## User verification

From the repository root, with the uv environment already installed:

```bash
bash tests/integration/verify_milestone3.sh cpu
bash tests/integration/verify_milestone3.sh cuda
```

CPU runs feedback, task/reset/recorder and earlier task regression tests,
short PPO/export and checkpoint tests. Estimate 1–4 minutes and 1–3 GiB RAM.
CUDA runs two PPO updates with 256 rows for each of Control and Cruise-Joint,
exports and measures 300 control steps over 16 rows, then evaluates the
classical baseline with the same settings. Estimate 2–8 minutes including
compiler startup and 2–5 GiB GPU memory. Both modes use unique output
directories under `outputs/milestone3/`.
No full policy-training budget is part of the smoke checks.

For the full P1 experiments run the separate quality modes:

```bash
bash tests/integration/verify_milestone3.sh p1-control
bash tests/integration/verify_milestone3.sh p1-cruise
```

Each runs 300 PPO updates, 2,048 rows and 24 steps/update (14,745,600
transitions), with matched baseline evaluation on 16 rows at seeds 100, 101
and 102. Planning estimate 10–30 minutes per task on the previously measured
GPU, approximately 2–6 GiB VRAM and 1–4 GiB host RAM, subject to throughput.
Run them independently. Control requires 80% joint coverage, 80% of rows
sustaining a 20 s joint hold and zero faults/task terminations in 60 s.
Cruise-Joint uses the same fraction gates with the contract 30 tolerances,
120 s joint hold and 300 s rollout. Reports and `status.tsv` are saved per
quality run. Failed quality gates retain all completed seed reports. The
P2 gate requires actual reusable low-level policy evidence.

## Full P1 acceptance evidence (2026-12-23, CHG-116)

The [acceptance record](test-results/2026-12-23-milestone3-p1-acceptance.md)
documents the user-run 25-method CPU regression, both CUDA smoke comparisons,
and six full quality comparisons. All Passed. Control reaches 93.08% mean
joint coverage and Cruise-Joint 98.87%, with 46/48 and 48/48 sustained rows
respectively and no task terminations or faults. Classical feedback remains
a strong nominal baseline. The pitch/heading/TAS export is available for P2;
the subsequent command-transition and hierarchy checks remain Planned.

CTL-001–007 · SCP-022/023/024 · ENV-001/002/003/007/009/011 · RL-001/006 ·
TST-446–453 · CHG-114
