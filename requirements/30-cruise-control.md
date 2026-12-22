# Cruise regulation and closed-loop tracking

CHG-107 · 2026-12-21 · SCP-022–024 · ENV-021–023 · TST-424–427

## Contracts

| ID | Requirement | Coverage |
| --- | --- | --- |
| ENV-021 | Extend a fresh basic-control configuration with trim-relative throttle, true airspeed, signed speed error, climb and ground-track rates. Support independent train and play settings, correlated aircraft trim and configurable disturbances, including a navigation-frame climb offset. Keep established task IDs and policy dimensions compatible. | TST-424/425 |
| ENV-022 | Report physical tracking accuracy, bias, drift, overshoot, settling, hold time and action variation for arbitrary batched scalar error channels and periodic angles. Isolate independent rows at resets and count terminal samples once. | TST-424/425/427 |
| ENV-023 | Let a task request a deterministic post-training rollout through the existing exported-policy play path. Keep CLI control over the number of evaluation steps and seed. Expose results in headless and interactive reports with distinct scopes. | TST-426/427 |

The [Cruise guide](../docs/tasks/Jsblab-Cruise-C172P.md) records the task
parameters, observation order, reset distributions, action mapping, reward
equation, training budget, termination settings and train/play commands.
The guide and [report definitions](../docs/tracking-metrics.md) are the
manual review references. The example weights, durations and tolerances
are configurable starting points. They do not assert control quality.

## Reuse and adaptations

The local references below are relative to both `../mjlab/src/mjlab/` and
`thirdparty/mjlab/src/mjlab/`. The port retains the existing licenses and
[attribution](../packages/jsblab/NOTICE.jsblab).

- Keep the `tasks/velocity/config/g1/` train/play registration pattern and
  `tasks/registry.py` copy-on-load semantics. Add one optional registration
  value for post-training evaluation, default zero. Reuse the existing
  `scripts/train.py` rank-zero export and `scripts/play.py` policy identity
  validation, observation normalization and reporting. The play configuration
  is freshly loaded and seeded separately from training.
- Reuse the copied `envs/mdp/rewards.py::action_rate_l2` directly and adapt
  `tasks/velocity/mdp/rewards.py::track_linear_velocity` exponential tracking
  to signed, limited recovery rates. Height and course are accumulated
  quantities. The desired rates approach zero as their errors vanish.
  Keep the original two-channel reward unchanged for existing policies.
- Extend the ported `envs/mdp/events.py::reset_root_state_uniform` adaptation
  with an optional climb offset, transformed through jsbsim_torch's inverse
  rotation. Omission preserves the original seven random samples. Reuse
  the backend's full trim solver, default controls, true airspeed sampler,
  native control layout, and the copied action and command managers.
  One cached flight sample per step is invalidated on a reset or resample.
  The aircraft registry supplies the example operating point. There is no
  aircraft-ID branch in the reward, environment or simulator.
- Reuse `managers/recorder_manager.py` callbacks. The flight environment
  provides terminal observations and raw actions in post-step extras. Delay
  automatic reset accounting until that final transition has been recorded.
  Explicit reset seeds the new row directly. The recorder maps task columns
  into a reusable PyTorch accumulator. No matching batched settling,
  overshoot or drift implementation was found in either mjlab tree.
  Preserve the four original evaluation fields and add a nested report.
  Window storage is bounded by batch, channels and tail length. Summary
  conversion to host scalars is deferred until reporting.
- The current statistics assume one setpoint per segment, use the shortest
  angular step and avoid differencing across reset boundaries. In future
  reference-changing tasks, split segments when the reference changes.
  Neither fitting a new model nor adding dependencies is required to
  evaluate an existing compatible policy.

## User verification

```bash
bash tests/integration/verify_cruise.sh
```

TST-424–426 use CPU. Allow 1–5 minutes and up to 4 GiB RAM with cached
dependencies. The script checks synthetic signals, C172P partial resets
and legacy contracts, then runs one small PPO update, an automatic
four-step export evaluation and checkpoint inference. It records source
revision, working tree status, test logs and run artifacts (including
dependency versions and evaluation JSON) in `outputs/cruise/cpu.<suffix>/`.
This smoke budget cannot measure long-term stability.

TST-427 uses the [training and matched play commands](../docs/tasks/Jsblab-Cruise-C172P.md#train).
Budget several hours on one CUDA GPU and approximately 2–6 GiB VRAM,
up to 8 GiB host memory as planning estimates. Preserve the actual
versions and results from `logs/rsl_rl/c172p_cruise/<timestamp>_control/`.
For the user-run comparison examine faults, terminations, time in tolerance,
peak errors, sustained holds and final-window drift against the zero-action
baseline. Check additional seeds before drawing generalization conclusions.
Compare checkpoint and export for the same seed. Use the Viser example to
inspect all three target/feedback pairs and throttle. The earlier 299-step
Heading comparison cannot establish Cruise convergence or long-run stability.

## Training evidence (2026-12-21)

User-run directory: `logs/rsl_rl/c172p_cruise/2026-12-21_21-12-49_control/`.
The run record and saved parameters specify CUDA device 0, training seed
42, 2,048 environments, 300 PPO updates, 24 control steps per update and
a 900-step episode horizon. This budget represents 14,745,600 environment
transitions. The TensorBoard event file contains all 300 updates.
`model_299.pt` and `exported/policy.pt` are present. The reported training
time reaches 6,929 s (approximately 1 h 55 min).

| Training scalar | Update 0 | Update 299 | Mean of last 50 recorded values |
| --- | ---: | ---: | ---: |
| Mean episode reward | -1070.28 | 538.47 | 535.98 |
| Mean episode length (steps) | 12.93 | 900 | 900 |
| Altitude reward | 0.01570 | 1.43389 | 1.43022 |
| Ground track reward | 0.01294 | 0.21676 | 0.21749 |
| Airspeed reward | 0.00873 | 0.75868 | 0.76169 |
| Climb rate reward | 0.00047 | 0.58335 | 0.58120 |
| Track rate reward | 0.00270 | 0.00107 | 0.00055 |

With rewards unscaled by dt and a 0.2 s control period, the episode
logger divides accumulated terms by the 180 s horizon. At update 299
the ground track and track rate terms reach approximately 14.5% and 0.18%
of their full-horizon theoretical maxima of 1.5 and 0.6, respectively.
Altitude, speed and climb rate scores reach approximately 95.6%, 94.8%
and 97.2% of their corresponding maxima. The final 50 altitude-limit
termination log values are zero. The weak lateral tracking merits
inspection of signed track errors, commanded surfaces and actual track
rate under deterministic play. Training completion does not establish
joint tracking success.

The initial directory inspection found no scheduled evaluation report.
The user subsequently completed the exported-policy rollout recorded below.

## Exported policy evaluation (2026-12-22)

The user ran `play Jsblab-Cruise-C172P --agent trained` with the exported
policy, device `cuda:0`, 16 environments, seed 100 and 1,500 control steps
per row. The report is
`logs/rsl_rl/c172p_cruise/2026-12-21_21-12-49_control/evaluation.json`
(SHA-256 `a2d0008021267a9f3153da58f662b2d1bdeb59d7a4081a16c044637903b211ff`).
The 24,000 samples form 16 segments of 300 s each. Mean reward is
0.604114. Physics faults, observation faults and altitude terminations are
all zero.

| Channel | Tolerance | MAE | RMSE | Peak absolute error | In-band fraction | Settled fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Altitude (ft) | 150 | 3.4535 | 8.9521 | 86.2793 | 100% | 100% |
| Ground track (deg) | 8 | 89.8560 | 103.8318 | 179.9976 | 4.57% | 0% |
| True airspeed (m/s) | 3 | 0.2410 | 0.2492 | 1.4154 | 100% | 100% |

The joint in-band fraction is 4.57% (1,097 transitions). The longest
joint hold is 2.0 s and zero of 16 rows achieve a 120 s hold. Altitude
tail bias is -1.039 ft, mean absolute tail drift is 0.0592 ft/s,
airspeed tail bias is +0.2430 m/s, and mean absolute airspeed tail drift
is 0.00975 m/s/s. The track tail drift is +19.204 deg/s with an equal
absolute mean. The continuous net angular displacement corresponds to
approximately 15.83 revolutions per row over the rollout on average.
Uniformly sampling all course angles relative to a constant reference
would yield 90 deg MAE, 103.923 deg RMSE and a 4.44% fraction within
8 deg. The reported angles and rates closely match persistent turning.
The final mean angular rate corresponds to a revolution about every
18.75 s. The aggregate report does not contain the actual bank angles,
command amplitudes or per-row trajectories.

The current additive tracking objective permits substantial height,
speed and climb-rate reward while the lateral error is large. Its
Gaussian course-rate score is nearly zero when the actual rate differs
greatly from the bounded desired rate. The trained policy appears to
have found a sustained turning behavior. Inspect the existing signed
course error, course rate, attitude and flight-control signals before
assigning a cause to a particular actuator. Compare a matched zero-action
trim baseline to separate nominal plant behavior from learned behavior.
Any revised lateral tracking objective should remain configurable and
reusable across aircraft and reference-following tasks.

TST-427's sustained joint tracking outcome is Failed for this seed.
The 300-update PPO training and exported-policy evaluation portions ran
successfully. Matched zero-action and checkpoint comparisons and held-out
seed evaluations remain Pending user execution.
