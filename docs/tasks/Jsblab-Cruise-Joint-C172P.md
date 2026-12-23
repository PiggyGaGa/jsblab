# Jsblab-Cruise-Joint-C172P

Basic control · C172P · Experiment `c172p_cruise_joint`

## Objective and start

Sustain 5,000 ft above the local NED origin, a 270° ground track and 50 m/s
true airspeed simultaneously. This task reuses the [Cruise task](Jsblab-Cruise-C172P.md)
environment factory, initial level trim and reset disturbances. The revised
reward and envelope are designed to improve lateral control alongside altitude
and airspeed. They require independent training and quality acceptance.

## Inputs and outputs

The 15 observation values, units and order are identical to the [Cruise input
table](Jsblab-Cruise-C172P.md#inputs-and-outputs). Actor and critic use the
same physical observation group with empirical normalization. The four actions
command the three named surfaces and trim-relative throttle, as in Cruise.
The existing VecEnv clips the raw action to [−1, 1] before the action terms.
Physics runs at 60 Hz and the policy at 5 Hz. The initial Gaussian exploration
standard deviation is 0.10, bounded to 0.02–0.25. Fresh training initializes
normalization with reset observations and the physical-unit prior configured
in `CRUISE_OBSERVATION_STD`.

## Domain randomization

The same independent uniform disturbances as [Cruise](Jsblab-Cruise-C172P.md#domain-randomization)
apply on reset. NED down position ±30 m, roll ±10°, pitch ±3°, yaw ±15°, body
velocity scale 0.96–1.04 and navigation-frame climb offset ±1 m/s. Commands
are fixed and still-air conditions apply. Seed, row identity and episode
number determine the samples. No wind, mass or sensor randomization is active.

## Reward and PPO loss

The original five positive Cruise reward weights are multiplied by 0.65.
The shared minimum-channel tracking score uses physical tolerance scales of
150 ft, 8° and 3 m/s, with `score = tolerance / (tolerance + abs(error))`.
The rate recovery terms retain the Cruise definitions and scales.

| Reward term | Weight |
| --- | ---: |
| Altitude | 0.195 |
| Ground track | 0.195 |
| Airspeed | 0.104 |
| Climb-rate recovery | 0.078 |
| Ground-track-rate recovery | 0.078 |
| Minimum of altitude, track and TAS scores | 0.35 |
| Squared action change | −0.01 |
| Task envelope or altitude-limit termination | −2.0 |

Each positive term contributes on every control step. The termination penalty
is applied once per violating transition. PPO uses the existing clipped
policy/value losses, 0.002 entropy coefficient, discount 0.99, GAE λ 0.95,
initial learning rate 0.0003 and two 64-unit hidden layers. The positive
tracking reward has a theoretical maximum of 1 per step.

## Train and play termination conditions

| Condition | Train | Play |
| --- | --- | --- |
| Episode length | 180 s, 900 control steps | Unlimited by default |
| Absolute altitude error greater than 1,000 ft | Terminate | Terminate |
| Height below 2,500 ft or above 10,000 ft | Terminate | Terminate |
| TAS below 30 or above 80 m/s | Terminate | Terminate |
| Absolute roll greater than 45° or pitch greater than 25° | Terminate | Terminate |
| Physics or observation fault | Terminate | Terminate and report |
| Reset | Restore trim and sample disturbances | Same |

All envelope inequalities are strict. Reaching the target does not terminate.
The finite training horizon is terminal under the existing Cruise convention.
The default training budget is 300 PPO updates with 24 steps per row. There
is no reward-based early stopping. The old `Jsblab-Cruise-C172P` configuration
and checkpoint identity remain available for the historical experiment.

## Train

```bash
uv run --locked --package jsblab train Jsblab-Cruise-Joint-C172P \
  --gpu-ids '[0]' --env.scene.num-envs 2048 --agent.seed 42 \
  --agent.max-iterations 300 --agent.num-steps-per-env 24 \
  --agent.run-name joint --post-train-eval-steps 1500 --eval-seed 100
```

The run is saved under `logs/rsl_rl/c172p_cruise_joint/`. Set `RUN` to the
actual run directory. `evaluation.json` contains the 300 s post-training
exported-policy assessment on 16 rows.

## Play and evaluation

```bash
uv run --locked --package jsblab --extra viewer play Jsblab-Cruise-Joint-C172P \
  --agent baseline --viewer viser --device cpu --num-envs 4 --max-extra-envs 3 --seed 100
```

```bash
uv run --locked --package jsblab --extra viewer play Jsblab-Cruise-Joint-C172P \
  --agent trained --policy-file "$RUN/exported/policy.pt" --viewer viser \
  --device cpu --num-envs 4 --max-extra-envs 3 --seed 100
```

For a full training and matched baseline comparison over seeds 100–102:

```bash
bash tests/integration/verify_milestone3.sh p1-cruise
```

Initial acceptance requires at least 80% joint tolerance coverage and at
least 80% of rows sustaining a 120 s joint hold in each 300 s rollout, zero
task terminations and zero simulation/observation faults. Compare per-channel
MAE, drift and action smoothness against the classical controller. The script
records the gate result for each seed under `outputs/milestone3/p1-cruise.*`.

## Sources

[Shared factory](../../packages/jsblab/src/jsblab/tasks/basic_control/basic_control_env_cfg.py),
[C172P configuration](../../packages/jsblab/src/jsblab/tasks/basic_control/config/c172p/env_cfgs.py),
[PPO parameters](../../packages/jsblab/src/jsblab/tasks/basic_control/config/c172p/rl_cfg.py),
[Milestone 3 contract](../../requirements/32-hierarchical-flight-control.md).

SCP-024 · CTL-003 · TST-454–456 · CHG-115
