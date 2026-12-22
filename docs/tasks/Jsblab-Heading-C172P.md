# Jsblab-Heading-C172P

Fixed-start ground track hold · Basic control · C172P · Experiment `c172p_track`

## Objective and start

Hold 5,000 ft above the local NED origin and fly west at 270° ground track from a repeatable airborne state. Check how quickly the controller corrects drift from this untrimmed start.

Start at 5,000 ft with level wings, zero pitch, heading 270° and forward body velocity 202.536 ft/s. Initial shaft speed is 2,400 rpm. Throttle and mixture commands are both 0.8. Flaps are locked at 0°.

## Inputs and outputs

The actor and critic use the same 11 observations in this order. Each network
normalizes its input. The two commands enter through signed errors.

| Indices | Observation | Units |
| --- | --- | --- |
| 0 | Height above the local north-east-down origin, positive up | ft |
| 1–2 | Pitch, roll | rad |
| 3–5 | Body velocity u, v, w along forward, right, down | ft/s |
| 6–8 | Body roll, pitch, yaw rates p, q, r | rad/s |
| 9 | Height minus commanded height | ft |
| 10 | Ground track minus commanded track, wrapped to (−180°, 180°] | deg |

The actor produces normalized aileron, elevator and rudder commands in that
order. Each is clipped to [−1, 1]. The flight controls combine these with
trim and map them to surface deflections. Throttle is outside the policy.
The critic estimates one state value for training. Each action lasts 0.2 s
(12 physics steps at 60 Hz).

## Domain randomization

No reset pose, speed or command randomization is enabled. Each reset restores the configured state and the fixed command. Use the trim variant to isolate changes due to the initial equilibrium.

The shared [reset event](../../packages/jsblab/src/jsblab/envs/mdp/events.py)
can vary local x/y/z offsets in metres, roll/pitch/yaw offsets in radians
and a positive speed scale. Configure `pose_range` and `speed_scale_range`
on the reset event. Use distinct seeds for held-out runs. Wind, mass,
aerodynamic coefficients, sensor noise and actuator delays are not
randomized by this task.

## Reward and PPO loss

Each step gives equal weight to the two tracking scores.

```text
reward = 0.5 × (150 / (150 + |height error in ft|)
              +   8 / (  8 + |ground track error in deg|))
```

Perfect tracking gives 1. Each score halves at 150 ft or 8° respectively.
There is no explicit penalty for airspeed, bank, control effort, slew rate
or fuel consumption. The reward is not multiplied by the timestep.

PPO minimizes clipped policy surrogate loss plus clipped value loss
(weight 1) minus 0.002 times mean policy entropy. Clipping uses 0.2,
discount is 0.99 and GAE λ is 0.95. The actor and critic each have two
64-unit hidden layers. The initial learning rate is 0.0003 with four
optimization epochs per update.

## Train and play termination conditions

The [Jsblab-Heading-C172P registration](../../packages/jsblab/src/jsblab/tasks/basic_control/config/c172p/__init__.py)
calls `c172p_cfg` separately for `env_cfg` (train) and `play_env_cfg`
(`play=True`). Each mode owns its `terminations` dictionary. Conditions
are checked per environment at the end of each control step.

| Condition | Train | Play |
| --- | --- | --- |
| `episode_limit` | 299 control steps (59.8 s), configurable with `--env.episode-length-s` | Disabled by default (`episode_length_s=None`). A positive `--episode-length-s` enables it. |
| `altitude_limit` | Reset if absolute height error exceeds 1,000 ft | Same 1,000 ft limit, configured independently |
| Ground track error or reaching the target | No reset | No reset |
| `physics_fault` (nonzero fault code) | End the affected episode | End the affected episode and pause Viser |
| `observation_fault` (invalid observation) | End the affected episode | End the affected episode and pause Viser |
| Automatic reset | Only finished environments | Only finished environments |

With a 5,000 ft target, the height limit triggers below 4,000 ft or above
6,000 ft relative to the NED origin. Equality is allowed. Both modes reset
to the fixed airborne start and 270° target.

To change just one mode, edit its `track_terminations(altitude_limit_ft=1000.0)`
in this task's registration. Passing `terminations={}` disables task terms
for that mode. During play, `--no-terminations` does this for one run.
Explicit episode limits and simulator and observation fault checks remain active.

### Training horizon and stopping criteria

The task treats the finite horizon as terminal, so PPO does not bootstrap
past it. Initial counters are staggered, so the first episode can be shorter.

**Training run.** The default budget is 300 PPO updates
(`--agent.max-iterations`). Each update in the example collects 24 steps
per environment, across resets if necessary. There is no automatic early
stop based on reward or tracking accuracy.

## Play and evaluation

Add `--episode-length-s 59.8` to restore the training horizon for play.
The independent `--steps` limit stops the session. Without it,
Viser runs until interrupted and headless evaluation runs 299 steps.

Check the initial altitude and track errors, then compare drift and recovery over the same time interval for zero actions and the trained controller.

Headless evaluation reports mean absolute height and track errors, the
fraction within both 150 ft and 8°, and altitude terminations.

## Train

Run from the repository root. This single-GPU example uses a starting budget
of 300 updates. Check convergence separately.

```bash
uv run --locked --package jsblab train Jsblab-Heading-C172P \
  --gpu-ids '[0]' --env.scene.num-envs 256 \
  --agent.max-iterations 300 --agent.num-steps-per-env 24 \
  --agent.seed 42 --agent.run-name control
```

## Play

Preview the initial conditions without a checkpoint. Click **Play** in
Viser and stop with Ctrl+C. Zero actions leave configured trim in effect.

```bash
uv run --locked --package jsblab --extra viewer play Jsblab-Heading-C172P \
  --agent zero --viewer viser --device cpu --num-envs 4 --max-extra-envs 3 --seed 100
```

Replace `<timestamp>` with the directory timestamp printed by training.
Use the same task ID and aircraft model for both commands below.

```bash
RUN="logs/rsl_rl/c172p_track/<timestamp>_control"
uv run --locked --package jsblab --extra viewer play Jsblab-Heading-C172P \
  --agent trained --checkpoint-file "$RUN/model_299.pt" \
  --viewer viser --device cpu --num-envs 4 --max-extra-envs 3 --seed 100

uv run --locked --package jsblab play Jsblab-Heading-C172P \
  --agent trained --policy-file "$RUN/exported/policy.pt" \
  --device cpu --num-envs 16 --steps 299 --episode-length-s 59.8 \
  --seed 100 --output "$RUN/evaluation.json"
```

### Milestone 2 training (single CUDA GPU)

The 300-update example can also be run with the `milestone2` run name.
With 256 environments and 24 steps per update, the budget is 1,843,200
transitions. Allow tens of minutes to several hours as an initial estimate
with roughly 1–3 GiB VRAM and up to 4 GiB host RAM. Compare controller
quality against the matched baseline and the milestone acceptance criteria.

```bash
uv run --locked --package jsblab train Jsblab-Heading-C172P \
  --gpu-ids '[0]' --env.scene.num-envs 256 \
  --agent.max-iterations 300 --agent.num-steps-per-env 24 \
  --agent.seed 42 --agent.run-name milestone2
```

Replace the timestamp with the actual directory and select the checkpoint
or exported policy for a matched headless evaluation.

```bash
JSBLAB_RUN_DIR="logs/rsl_rl/c172p_track/<timestamp>_milestone2"
uv run --locked --package jsblab play Jsblab-Heading-C172P \
  --checkpoint-file "$JSBLAB_RUN_DIR/model_299.pt" \
  --device cuda:0 --num-envs 16 --steps 299 --episode-length-s 59.8 --seed 100 \
  --output "$JSBLAB_RUN_DIR/evaluation.json"

uv run --locked --package jsblab play Jsblab-Heading-C172P \
  --policy-file "$JSBLAB_RUN_DIR/exported/policy.pt" \
  --device cuda:0 --num-envs 16 --steps 299 --episode-length-s 59.8 --seed 100 \
  --output "$JSBLAB_RUN_DIR/export-evaluation.json"
```

Resume the completed run for 300 additional updates:

```bash
uv run --locked --package jsblab train Jsblab-Heading-C172P \
  --gpu-ids '[0]' --env.scene.num-envs 256 \
  --agent.resume True --agent.load-run '<timestamp>_milestone2' \
  --agent.load-checkpoint 'model_299.pt' \
  --agent.max-iterations 300 --agent.num-steps-per-env 24 \
  --agent.seed 42 --agent.run-name milestone2_resumed
```

The resumed run saves `model_599.pt` after iteration 599 and exports a
new policy. See [checkpoint continuation](../get-started.md#resume),
[Viser playback](../flight-viewer.md) and the
[Milestone 2 acceptance workflow](../../requirements/23-generic-milestone.md#unified-milestone-2-acceptance).

## Sources

[Task registration](../../packages/jsblab/src/jsblab/tasks/basic_control/config/c172p/__init__.py) ·
[Aircraft and reset settings](../../packages/jsblab/src/jsblab/tasks/basic_control/config/c172p/env_cfgs.py) ·
[Environment](../../packages/jsblab/src/jsblab/tasks/basic_control/basic_control_env_cfg.py) ·
[MDP terms](../../packages/jsblab/src/jsblab/tasks/basic_control/mdp/) ·
[Height limit](../../packages/jsblab/src/jsblab/tasks/basic_control/mdp/terminations.py) ·
[Episode handling](../../packages/jsblab/src/jsblab/envs/manager_based_rl_env.py) ·
[Training loop](../../packages/jsblab/src/jsblab/scripts/train.py) ·
[PPO configuration](../../packages/jsblab/src/jsblab/tasks/basic_control/config/c172p/rl_cfg.py) ·
[Algorithm defaults](../../packages/jsblab/src/jsblab/rl/config.py)

SCP-024 · ENV-020 · TST-422/423 · CHG-105/106
