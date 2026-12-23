# Jsblab-Control-C172P

Basic control · C172P · Experiment `c172p_control`

## Objective and start

Track independently sampled nose pitch, nose heading and true airspeed
commands in airborne flight. Heading is clockwise from NED north. Start from
50 m/s still-air level trim at 5,000 ft above the local NED origin, with
disturbed initial state and fixed mixture 0.8, flaps locked at 0°.

## Inputs and outputs

Actor and critic receive the same 13 physical observation values, normalized
by their rsl-rl networks. There is no sensor noise, delay or history in this
task. Physics is 60 Hz and the policy is 5 Hz.

| Index | Input | Unit |
| --- | --- | --- |
| 0 | Height above NED origin | ft |
| 1–2 | Pitch, roll | rad |
| 3–5 | Body velocities u, v, w | ft/s |
| 6–8 | Body rates p, q, r | rad/s |
| 9 | Actual pitch minus target pitch | rad |
| 10 | Actual nose heading minus target heading, wrapped to (−180°, 180°] | deg |
| 11 | True airspeed | m/s |
| 12 | True airspeed minus target | m/s |

| Output | Effect |
| --- | --- |
| 0–2 | Aileron, elevator, rudder commands clipped to [−1, 1] |
| 3 | Throttle correction relative to trim, resulting throttle clipped to [0, 1] |

The baseline and RL policies both use this observation and action space. Zero
actions preserve the trim control inputs. The VecEnv clips policy actions to
[-1, 1] before the named control actions and the action-rate reward.

## Domain randomization

Each row independently samples uniform reset offsets with deterministic
environment/episode streams. Commands are sampled independently of the start
disturbances and held for the episode. Train and play use the same ranges.

| Variable | Range |
| --- | --- |
| NED down position offset | ±30 m |
| Roll, pitch, yaw offset | ±10°, ±3°, ±15° |
| Body velocity scale | 0.96–1.04 |
| Target pitch | −2° to 5°, stored in radians |
| Target nose heading | 240°–300° |
| Target true airspeed | 47–53 m/s |

Wind, mass and sensor variation are disabled. Change command bounds and
initial-state ranges in `attitude_control_cfg` and `randomized_start_cfg`.

## Reward and PPO loss

For each signed tracking error `e`, define `score = tolerance / (tolerance + abs(e))`.
Tolerances are 2° in radians, 8° and 3 m/s for pitch, heading and TAS.

| Reward term | Weight |
| --- | ---: |
| Pitch tracking | 0.25 |
| Heading tracking | 0.25 |
| Airspeed tracking | 0.20 |
| Minimum of all three tracking scores | 0.30 |
| Squared raw action change | −0.01 |
| Flight envelope termination | −2.0 |

The joint term encourages simultaneous tracking. Rewards are per control step.
The envelope penalty is applied once on the violating transition. PPO uses the same clipped policy and
value loss, entropy coefficient 0.002, learning rate 0.0003, discount 0.99,
GAE λ 0.95 and two 64-unit hidden layers as the C172P Cruise configuration.

Fresh training initializes the running actor/critic normalization from the
reset batch with the configured physical-unit standard deviations. The
initial Gaussian standard deviation is 0.10 and its allowed range is
0.02–0.25. This reduces large unconditioned initial actions while retaining
full actuator authority. Restored checkpoints retain their learned normalizer
state. The physical observations and output dimensions remain the same.

## Train and play termination conditions

| Condition | Train | Play |
| --- | --- | --- |
| Episode limit | 60 s (300 control steps), finite horizon | Unlimited by default, positive `--episode-length-s` overrides |
| Height below 2,500 ft or above 10,000 ft | Terminate | Terminate |
| TAS below 30 or above 80 m/s | Terminate | Terminate |
| Absolute roll above 65° or pitch above 35° | Terminate | Terminate |
| Simulator or observation fault | Terminate | Terminate and report |
| Reset | Restore trim, resample disturbed initial state and commands | Same |

The envelope uses strict inequalities. Meeting the envelope boundary or reaching
the command does not end an episode. A finite horizon is terminal under the
task's training convention. Reset affects only the terminated environments.
The default training budget is 300 PPO updates with 24 control steps per row
per update. There is no early stopping criterion based on reward.

## Train

```bash
uv run --locked --package jsblab train Jsblab-Control-C172P \
  --gpu-ids '[0]' --env.scene.num-envs 2048 --agent.seed 42 \
  --agent.max-iterations 300 --agent.num-steps-per-env 24 \
  --agent.run-name control --post-train-eval-steps 300 --eval-seed 100
```

Set `RUN` to the actual run directory printed by training, for example
`logs/rsl_rl/c172p_control/<timestamp>_control`. Check `evaluation.json`,
`run.json` and `exported/policy.pt` in that directory.

For a complete user-run training and held-out evaluation batch, use
`bash tests/integration/verify_milestone3.sh p1-control` from the repository root.
It performs fresh training with the above budget and evaluates seeds 100–102.

## Play and evaluation

```bash
uv run --locked --package jsblab --extra viewer play Jsblab-Control-C172P \
  --agent baseline --viewer viser --device cpu --num-envs 4 --max-extra-envs 3 --seed 100
```

```bash
uv run --locked --package jsblab --extra viewer play Jsblab-Control-C172P \
  --agent trained --policy-file "$RUN/exported/policy.pt" --viewer viser \
  --device cpu --num-envs 4 --max-extra-envs 3 --seed 100
```

The viewer displays the target, actual value and error for each control command.
For matched comparisons, use the same device, seed, batch, physics mode and
session length. The initial quality targets are 80% joint tolerance coverage,
80% of rows sustaining at least 20 s of joint tracking, zero faults and zero
envelope terminations in a 60 s evaluation. These targets are proposed
acceptance criteria. Record results on multiple held-out seeds.

```bash
for seed in 100 101 102; do
  uv run --locked --package jsblab play Jsblab-Control-C172P \
    --agent baseline --device cuda:0 --num-envs 16 --steps 300 --seed "$seed" \
    --output "$RUN/baseline-${seed}.json"
  uv run --locked --package jsblab play Jsblab-Control-C172P \
    --agent trained --policy-file "$RUN/exported/policy.pt" \
    --device cuda:0 --num-envs 16 --steps 300 --seed "$seed" \
    --output "$RUN/evaluation-${seed}.json"
  uv run --locked --package jsblab tests/integration/check_tracking_reports.py \
    "$RUN/evaluation-${seed}.json" "$RUN/baseline-${seed}.json" --mode tracking \
    --min-joint 0.8 --min-sustained 0.8 --no-task-terminations \
    --output "$RUN/comparison-${seed}.json"
done
```

The comparison checks `policy_terminations.flight_envelope` as part of the
gate. The evaluation summary includes per-channel tracking error,
drift, settling, joint hold and action smoothness. Baseline gains are initial
reference values; tuning and learned-policy quality require experiments.

## Sources

[Task registration](../../packages/jsblab/src/jsblab/tasks/basic_control/config/c172p/__init__.py),
[aircraft and task config](../../packages/jsblab/src/jsblab/tasks/basic_control/config/c172p/env_cfgs.py),
[shared environment factory](../../packages/jsblab/src/jsblab/tasks/basic_control/basic_control_env_cfg.py),
[MDP terms](../../packages/jsblab/src/jsblab/tasks/basic_control/mdp/attitude_control.py),
[milestone contract](../../requirements/32-hierarchical-flight-control.md).

SCP-024 · CTL-001–003 · ENV-020/022 · TST-446–449 · CHG-114
