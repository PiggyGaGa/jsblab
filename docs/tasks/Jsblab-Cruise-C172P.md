# Jsblab-Cruise-C172P

Basic control · C172P · Experiment `c172p_cruise`

## Objective and start

See [Cruise-Joint](Jsblab-Cruise-Joint-C172P.md) for the related task with a
joint tracking reward, additional flight-envelope limits and conditioned PPO
startup. This guide describes the original Cruise task.

Recover from a disturbed airborne start and sustain level flight at 5,000 ft
above the local north-east-down (NED) origin, 270° ground track clockwise
from north and 50 m/s true airspeed. Track is the direction of travel.

The flight backend solves full level trim before the batch starts. It uses
the aircraft XML, a mixture of 0.8 and flaps locked at 0°. Each reset starts
from the solved attitude, speed, engine state and controls. Disturbances
are applied to that reference. A failed trim prevents startup.

This task needs a new policy. The Heading policies have 11 inputs and three
outputs and retain their original task IDs and checkpoint checks.

## Inputs and outputs

Actor and critic each normalize the same 15 input values. The critic predicts
one value. The actor receives a single current observation without injected
sensor noise or delay. Each control interval is 0.2 s (12 physics steps at 60 Hz).

| Index | Input | Unit |
| --- | --- | --- |
| 0 | Height above NED origin, positive up | ft |
| 1–2 | Pitch, roll | rad |
| 3–5 | Forward, right, down body velocities | ft/s |
| 6–8 | Body rates p, q, r | rad/s |
| 9 | Actual height minus target | ft |
| 10 | Actual ground track minus target, wrapped to (−180°, 180°] | deg |
| 11–12 | True airspeed, true airspeed minus target | m/s |
| 13 | Climb rate from negative NED down velocity | m/s |
| 14 | Shortest signed ground track change per second, zero on reset | deg/s |

| Output | Effect |
| --- | --- |
| 0–2 | Aileron, elevator and rudder commands clipped to [−1, 1]. The aircraft flight controls add surface trim. |
| 3 | Throttle change relative to each aircraft's solved trim throttle. The resulting command is clipped to [0, 1]. |

Zero action preserves the trim controls, including throttle. The disturbed
state can still move. The fourth action is relative to trim every step and
never accumulates. Engine power depends on the propulsion model.

## Domain randomization

Train and play sample the following uniform offsets independently by seed,
environment ID and episode number on ordinary resets. Set them on
`events["flight_start"].params`. The CLI examples use training seed 42 and
evaluation seed 100. Repeat the evaluation with additional seeds.

| Setting | Range |
| --- | --- |
| NED down position offset | ±30 m |
| Roll, pitch and yaw offsets | ±10°, ±3°, ±15° respectively, configured in radians |
| Body velocity scale | 0.96–1.04 before the climb perturbation |
| Additional positive-up velocity | ±1 m/s in the navigation frame, rotated into the body frame |

Attitude also affects climb rate. The extra vertical component can change
the final airspeed. Horizontal position offsets are supported and disabled.
Reference commands are fixed. This task does not randomize weather, mass,
aerodynamic parameters, sensor noise or delays.

## Reward and PPO loss

Let h, c and v be the signed height, track and speed errors in ft, deg and
m/s respectively. Let w be climb rate and r be ground track rate. The
following per-step reward uses physical units before network normalization.

```text
desired_w = clip(−0.02 h, −3, 3) m/s
desired_r = clip(−0.15 c, −3, 3) deg/s

reward = 0.30 × 150 / (150 + |h|)
       + 0.30 ×   8 / (  8 + |c|)
       + 0.16 ×   3 / (  3 + |v|)
       + 0.12 × exp(−((w − desired_w) / 1.5)²)
       + 0.12 × exp(−((r − desired_r) / 1.0)²)
       − 0.01 × sum((raw_action − previous_raw_action)²)
```

The rate terms favor recovery toward the target and approach zero desired
rate near it. The action penalty uses raw outputs before clipping and a zero
previous action after reset. There is no separate terminal bonus, fuel or
bank penalty, or multiplication by the timestep. All weights and scales
are configurable starting values.

PPO uses a clipped policy surrogate, clipped value loss with coefficient 1
and an entropy bonus of 0.002. Clip ratio is 0.2, discount 0.99, GAE λ 0.95,
initial learning rate 0.0003 and optimization epochs per update 4.
Both networks have two 64-unit hidden layers.

## Train and play termination conditions

The [registration](../../packages/jsblab/src/jsblab/tasks/basic_control/config/c172p/__init__.py)
creates independent `env_cfg` and `play_env_cfg` with `cruise_cfg`.

| Condition | Train | Play |
| --- | --- | --- |
| Episode limit | 180 s or 900 control steps. Override with `--env.episode-length-s`. | No timeout by default (`episode_length_s=None`). A positive `--episode-length-s` enables one. |
| Absolute height error > 1,000 ft | Reset below 4,000 ft or above 6,000 ft. Equality is allowed. | Same, independently configured via `track_terminations`. |
| Airspeed or track deviation, reaching the target | No reset | No reset |
| Nonzero physics fault or invalid observation | End affected episode | End affected episode and pause Viser. Headless evaluation reports failure. |
| Reset scope | Only finished rows, resampled around trim | Same |

`--no-terminations` removes task terms for that play run. Explicit time limits
and backend fault handling stay active.

### Training horizon and stopping criteria

The finite horizon ends the episode without timeout bootstrapping. Initial
episode counters are staggered so the first episode can end sooner.
The training budget defaults to 300 PPO updates with 24 steps per environment
per update. There is no reward-based early stop. Automatic evaluation runs
after export and does not update the policy.

## Train

From the repository root, with a CUDA device available, run

```bash
uv run --locked --package jsblab train Jsblab-Cruise-C172P \
  --gpu-ids '[0]' --env.scene.num-envs 256 --agent.seed 42 \
  --agent.max-iterations 300 --agent.num-steps-per-env 24 \
  --agent.run-name control --post-train-eval-steps 1500 --eval-seed 100
```

The printed run directory contains the final checkpoint, exported policy,
training settings and `evaluation.json`. By default the exported policy is
evaluated on 16 fresh play environments for 300 simulated seconds.
Use `--post-train-eval-steps 0` to skip that rollout.

## Play

Preview the disturbed trim baseline without a policy. Click **Play** in
Viser and use Ctrl+C in the terminal to end the session.

```bash
uv run --locked --package jsblab --extra viewer play Jsblab-Cruise-C172P \
  --agent zero --viewer viser --device cpu --num-envs 4 --max-extra-envs 3 --seed 100
```

Replace the timestamp with the one printed by the fresh 300-update run.

```bash
RUN="logs/rsl_rl/c172p_cruise/<timestamp>_control"
uv run --locked --package jsblab --extra viewer play Jsblab-Cruise-C172P \
  --agent trained --checkpoint-file "$RUN/model_299.pt" --viewer viser \
  --device cpu --num-envs 4 --max-extra-envs 3 --seed 100 --output "$RUN/session.json"
```

## Play and evaluation

The classical cascaded feedback policy uses the same actor observation values,
action channels and reset conditions as PPO. Select it with `--agent baseline`.
To compare the existing exported Cruise strategy against this controller on
the 300 s evaluation horizon, regenerate both reports with the current source:

```bash
uv run --locked --package jsblab play Jsblab-Cruise-C172P \
  --agent baseline --device cuda:0 --num-envs 16 --seed 100 --steps 1500 \
  --output "$RUN/feedback-baseline.json"
uv run --locked --package jsblab play Jsblab-Cruise-C172P \
  --agent trained --policy-file "$RUN/exported/policy.pt" \
  --device cuda:0 --num-envs 16 --seed 100 --steps 1500 \
  --output "$RUN/feedback-comparison-policy.json"
uv run --locked --package jsblab tests/integration/check_tracking_reports.py \
  "$RUN/feedback-comparison-policy.json" "$RUN/feedback-baseline.json" \
  --mode tracking --output "$RUN/feedback-comparison.json"
```

The comparison includes per-channel errors, joint tolerance coverage, drift,
action smoothness and the 120 s sustained-hold result. The baseline's gains
are initial settings and require evaluation.

In Analysis compare the three targets, actual values and signed errors.
Inspect Climb rate, Ground track rate, RL Actions and RL Clipping. For
matched headless evaluation, use the same batch, device, seed and duration.

```bash
uv run --locked --package jsblab play Jsblab-Cruise-C172P \
  --agent zero --device cuda:0 --num-envs 16 --seed 100 --steps 1500 \
  --output "$RUN/baseline.json"
uv run --locked --package jsblab play Jsblab-Cruise-C172P \
  --agent trained --policy-file "$RUN/exported/policy.pt" \
  --device cuda:0 --num-envs 16 --seed 100 --steps 1500 \
  --output "$RUN/export-evaluation.json"
```

The joint tolerance is 150 ft, 8° and 3 m/s. Inspect sustained holds over
120 s, error drift in the final 10 s, peak errors and reset counts together.
A high reward alone cannot demonstrate stable tracking. The legacy
`fraction_within_150_ft_and_8_deg` omits speed. Use
`task_metrics.tracking.joint_fraction_in_band` for all three channels.
See [tracking report definitions](../tracking-metrics.md).

## Sources

[Aircraft and reset settings](../../packages/jsblab/src/jsblab/tasks/basic_control/config/c172p/env_cfgs.py) ·
[Shared task configuration](../../packages/jsblab/src/jsblab/tasks/basic_control/basic_control_env_cfg.py) ·
[MDP terms](../../packages/jsblab/src/jsblab/tasks/basic_control/mdp/) ·
[PPO configuration](../../packages/jsblab/src/jsblab/tasks/basic_control/config/c172p/rl_cfg.py) ·
[Algorithm defaults](../../packages/jsblab/src/jsblab/rl/config.py)

SCP-024 · ENV-021–023 · TST-424–427 · CHG-107
